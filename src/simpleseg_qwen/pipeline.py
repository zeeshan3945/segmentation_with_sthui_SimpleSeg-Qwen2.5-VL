from __future__ import annotations

import json
import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import List, Sequence

import numpy as np
import torch
from PIL import Image, ImageDraw
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoProcessor


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


@dataclass
class RunResult:
    processed_images: int
    produced_annotations: int
    skipped_images: int
    output_annotations_path: Path
    output_painted_dir: Path


class RegexPatterns:
    NUMBER = r"-?(?:\d+(?:\.\d+)?|\.\d+)"
    POINT = rf"\[\s*{NUMBER}\s*,\s*{NUMBER}\s*\]"
    POLYGON = rf"\[\s*{POINT}(?:\s*,\s*{POINT}){{2,}}\s*\]"


class BatchSegmentationRunner:
    def __init__(
        self,
        model_name: str = "sthui/SimpleSeg-Qwen2.5-VL",
        max_new_tokens: int = 4096,
        device_map: str = "auto",
        quantization: str = "none",
        verbose: bool = True,
    ) -> None:
        self.model_name = model_name
        self.max_new_tokens = max_new_tokens
        self.device_map = device_map
        self.quantization = quantization
        self.verbose = verbose
        model_kwargs = {
            "dtype": "auto",
            "trust_remote_code": True,
        }

        if self.quantization not in {"none", "4bit", "8bit"}:
            raise ValueError("quantization must be one of: none, 4bit, 8bit")

        if self.quantization in {"4bit", "8bit"}:
            try:
                from transformers import BitsAndBytesConfig
            except ImportError as exc:
                raise RuntimeError(
                    "Quantization requested but bitsandbytes is not available.\n"
                    "Install dependencies with:\n"
                    "pip install -r requirements.txt"
                ) from exc

            if self.quantization == "4bit":
                model_kwargs["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True)
            else:
                model_kwargs["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)

        if self.device_map == "auto":
            model_kwargs["device_map"] = "auto"
        elif self.device_map not in {"cuda", "cpu"}:
            raise ValueError("device_map must be one of: auto, cuda, cpu")

        try:
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_name,
                **model_kwargs,
            )
        except TypeError as exc:
            msg = str(exc)
            if "tie_weights" in msg and "recompute_mapping" in msg:
                raise RuntimeError(
                    "Incompatible transformers version detected for this model.\n"
                    "Please reinstall dependencies with the pinned versions:\n"
                    "pip install --upgrade --force-reinstall -r requirements.txt"
                ) from exc
            raise
        except ImportError as exc:
            msg = str(exc)
            if "bitsandbytes" in msg:
                raise RuntimeError(
                    "Quantization backend is not ready.\n"
                    "Install/upgrade bitsandbytes with:\n"
                    "pip install -U bitsandbytes"
                ) from exc
            raise

        if self.device_map in {"cuda", "cpu"}:
            try:
                self.model = self.model.to(self.device_map)
            except torch.OutOfMemoryError as exc:
                if self.device_map == "cuda":
                    raise RuntimeError(
                        "CUDA OOM while forcing full model on GPU.\n"
                        "Try one of these:\n"
                        "1) --device-map auto --quantization 8bit\n"
                        "2) --device-map auto --quantization 4bit\n"
                        "3) Reduce other GPU memory usage / use a larger GPU"
                    ) from exc
                raise

        self.processor = AutoProcessor.from_pretrained(
            self.model_name,
            trust_remote_code=True,
        )
        self.input_device = self._resolve_input_device()
        if self.verbose:
            self._print_runtime_info()

    def run_on_folder(
        self,
        input_folder: str | Path,
        prompt: str,
        output_folder: str | Path,
        category_name: str,
    ) -> RunResult:
        input_dir = Path(input_folder).expanduser().resolve()
        output_dir = Path(output_folder).expanduser().resolve()
        painted_dir = output_dir / "painted_images"
        annotations_path = output_dir / "annotations.json"

        if not input_dir.exists() or not input_dir.is_dir():
            raise ValueError(f"Input folder does not exist or is not a directory: {input_dir}")

        output_dir.mkdir(parents=True, exist_ok=True)
        painted_dir.mkdir(parents=True, exist_ok=True)

        image_files = self._collect_images(input_dir)
        if not image_files:
            raise ValueError(f"No supported image files found in: {input_dir}")

        coco = self._empty_coco(category_name)
        annotation_id = 1
        skipped_images = 0

        for image_id, image_path in enumerate(tqdm(image_files, desc="Segmenting"), start=1):
            try:
                image = Image.open(image_path).convert("RGB")
                width, height = image.size

                response = self._get_response(image_path, prompt, image)
                polygons = self._parse_polygons(response)
                polygons_px = self._to_pixel_polygons(polygons, width, height)

                painted_image = self._paint_image(image, polygons_px)
                relative_name = image_path.relative_to(input_dir)
                painted_path = (painted_dir / relative_name).with_suffix(".png")
                painted_path.parent.mkdir(parents=True, exist_ok=True)
                painted_image.save(painted_path)

                coco["images"].append(
                    {
                        "id": image_id,
                        "width": width,
                        "height": height,
                        "file_name": str(relative_name).replace("\\", "/"),
                        "license": 0,
                        "flickr_url": "",
                        "coco_url": "",
                        "date_captured": 0,
                    }
                )

                for polygon in polygons_px:
                    segmentation = self._polygon_to_segmentation(polygon)
                    if not segmentation:
                        continue

                    bbox = self._bbox_from_polygon(polygon)
                    area = self._polygon_area(polygon)
                    coco["annotations"].append(
                        {
                            "id": annotation_id,
                            "image_id": image_id,
                            "category_id": 1,
                            "segmentation": [segmentation],
                            "area": float(area),
                            "bbox": [float(v) for v in bbox],
                            "iscrowd": 0,
                            "attributes": {"occluded": False},
                        }
                    )
                    annotation_id += 1
            except Exception as exc:
                print(f"[WARN] Skipping {image_path}: {exc}")
                skipped_images += 1
                continue

        with annotations_path.open("w", encoding="utf-8") as f:
            json.dump(coco, f, indent=2)

        return RunResult(
            processed_images=len(coco["images"]),
            produced_annotations=len(coco["annotations"]),
            skipped_images=skipped_images,
            output_annotations_path=annotations_path,
            output_painted_dir=painted_dir,
        )

    def _get_response(self, image_path: Path, prompt: str, image: Image.Image) -> str:
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": str(image_path)},
                    {"type": "text", "text": prompt},
                ],
            }
        ]
        text = self.processor.apply_chat_template(
            messages,
            add_generation_prompt=True,
            return_tensors="pt",
        )
        inputs = self.processor(
            images=image,
            text=text,
            return_tensors="pt",
            padding=True,
            truncation=True,
        )
        inputs = inputs.to(self.input_device)

        generated_ids = self.model.generate(**inputs, max_new_tokens=self.max_new_tokens)
        generated_ids_trimmed = [
            out_ids[len(in_ids) :] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
        ]
        response = self.processor.batch_decode(
            generated_ids_trimmed,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )[0]
        return response

    def _resolve_input_device(self) -> torch.device:
        if self.device_map == "cpu":
            return torch.device("cpu")
        if self.device_map == "cuda":
            return torch.device("cuda")

        hf_map = getattr(self.model, "hf_device_map", None)
        if isinstance(hf_map, dict):
            for mapped_device in hf_map.values():
                if isinstance(mapped_device, int):
                    return torch.device(f"cuda:{mapped_device}")
                mapped_str = str(mapped_device)
                if mapped_str.startswith("cuda"):
                    return torch.device(mapped_str)

        if torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")

    def _print_runtime_info(self) -> None:
        print(f"[INFO] Requested device_map: {self.device_map}")
        print(f"[INFO] Quantization: {self.quantization}")
        print(f"[INFO] Input tensors device: {self.input_device}")

        hf_map = getattr(self.model, "hf_device_map", None)
        if isinstance(hf_map, dict):
            print(f"[INFO] Model device map summary: {self._summarize_device_map(hf_map)}")
        else:
            model_device = getattr(self.model, "device", None)
            print(f"[INFO] Model device: {model_device}")

    @staticmethod
    def _summarize_device_map(device_map: dict) -> str:
        counts: dict[str, int] = {}
        for mapped_device in device_map.values():
            key = str(mapped_device)
            counts[key] = counts.get(key, 0) + 1
        parts = [f"{device}={count}" for device, count in sorted(counts.items())]
        return ", ".join(parts)

    @staticmethod
    def _parse_polygons(response: str) -> List[List[List[float]]]:
        matches = [m.group(0) for m in re.finditer(RegexPatterns.POLYGON, response, re.DOTALL)]
        polygons: List[List[List[float]]] = []
        for raw in matches:
            try:
                polygon = json.loads(raw)
                if isinstance(polygon, list) and len(polygon) >= 3:
                    polygons.append(polygon)
            except json.JSONDecodeError:
                continue
        return polygons

    @staticmethod
    def _to_pixel_polygons(
        polygons: Sequence[Sequence[Sequence[float]]],
        width: int,
        height: int,
    ) -> List[np.ndarray]:
        result: List[np.ndarray] = []
        for polygon in polygons:
            arr = np.asarray(polygon, dtype=np.float32)
            if arr.ndim != 2 or arr.shape[1] != 2 or arr.shape[0] < 3:
                continue

            if float(np.nanmax(arr)) <= 1.5:
                arr = arr * np.array([width, height], dtype=np.float32)

            arr[:, 0] = np.clip(arr[:, 0], 0, width - 1)
            arr[:, 1] = np.clip(arr[:, 1], 0, height - 1)
            result.append(arr)
        return result

    @staticmethod
    def _paint_image(image: Image.Image, polygons: Sequence[np.ndarray]) -> Image.Image:
        mask = Image.new("L", image.size, 0)
        draw = ImageDraw.Draw(mask)
        for polygon in polygons:
            points = [(float(x), float(y)) for x, y in polygon]
            draw.polygon(points, fill=255)

        overlay = Image.new("RGBA", image.size, (255, 0, 0, 110))
        image_rgba = image.convert("RGBA")
        painted = Image.composite(overlay, image_rgba, mask)
        return painted.convert("RGB")

    @staticmethod
    def _polygon_to_segmentation(polygon: np.ndarray) -> List[float]:
        if polygon.shape[0] < 3:
            return []
        return [float(v) for point in polygon.tolist() for v in point]

    @staticmethod
    def _bbox_from_polygon(polygon: np.ndarray) -> List[float]:
        x_coords = polygon[:, 0]
        y_coords = polygon[:, 1]
        x_min = float(np.min(x_coords))
        y_min = float(np.min(y_coords))
        x_max = float(np.max(x_coords))
        y_max = float(np.max(y_coords))
        return [x_min, y_min, x_max - x_min, y_max - y_min]

    @staticmethod
    def _polygon_area(polygon: np.ndarray) -> float:
        x = polygon[:, 0]
        y = polygon[:, 1]
        return float(0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))

    @staticmethod
    def _collect_images(input_dir: Path) -> List[Path]:
        images = [p for p in sorted(input_dir.rglob("*")) if p.suffix.lower() in IMAGE_EXTENSIONS]
        return images

    @staticmethod
    def _empty_coco(category_name: str) -> dict:
        return {
            "licenses": [],
            "info": {
                "year": datetime.now().year,
                "version": "1.0",
                "description": "Generated by SimpleSeg-Qwen2.5-VL batch pipeline",
                "contributor": "",
                "url": "",
                "date_created": datetime.now().isoformat(),
            },
            "categories": [{"id": 1, "name": category_name, "supercategory": ""}],
            "images": [],
            "annotations": [],
        }
