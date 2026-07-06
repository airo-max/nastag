from __future__ import annotations

import argparse
import csv
import json
import math
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml
from PIL import Image, UnidentifiedImageError
from tqdm import tqdm


DEFAULT_INPUT = r"\\Wr_nas\品牌部图片\【FunWestDoll】"
DEFAULT_OUTPUT = r"\\Wr_nas\新人培训\airo\FWtag"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
SKIP_NAMES = {".ds_store", "thumbs.db"}


@dataclass
class Tag:
    id: str
    name: str
    prompts: list[str]


@dataclass
class Package:
    path: Path
    images: list[Path]


def load_tags(path: Path) -> list[Tag]:
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    tags: list[Tag] = []
    for item in data.get("tags", []):
        prompts = item.get("prompts") or [item["name"]]
        tags.append(Tag(id=item["id"], name=item["name"], prompts=list(prompts)))
    if not tags:
        raise ValueError(f"No tags found in {path}")
    return tags


def is_image(path: Path) -> bool:
    return path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS and path.name.lower() not in SKIP_NAMES


def discover_packages(root: Path, min_images: int = 1, max_packages: int | None = None) -> list[Package]:
    packages: list[Package] = []
    for current, dirs, files in os.walk(root):
        dirs[:] = [d for d in dirs if d.lower() not in SKIP_NAMES]
        current_path = Path(current)
        images = [current_path / name for name in files if is_image(current_path / name)]
        if len(images) >= min_images:
            packages.append(Package(path=current_path, images=sorted(images, key=lambda p: p.name.lower())))
            if max_packages and len(packages) >= max_packages:
                break
    return packages


def evenly_sample(items: list[Path], min_count: int, max_count: int) -> list[Path]:
    if len(items) <= max_count:
        return items
    target = min(max_count, max(min_count, 5))
    if target <= 1:
        return [items[0]]
    indexes = sorted({round(i * (len(items) - 1) / (target - 1)) for i in range(target)})
    return [items[i] for i in indexes]


def safe_open_image(path: Path) -> Image.Image | None:
    try:
        image = Image.open(path)
        image.load()
        return image.convert("RGB")
    except (OSError, UnidentifiedImageError):
        return None


def heuristic_scores(package: Package, tags: list[Tag]) -> list[dict[str, Any]]:
    text = str(package.path).lower()
    scored = []
    for tag in tags:
        haystack = " ".join([tag.id, tag.name, *tag.prompts]).lower()
        score = 0.0
        if tag.name.lower() in text or tag.id.lower() in text:
            score += 0.85
        for token in haystack.replace("/", " ").replace("-", " ").split():
            if len(token) >= 3 and token in text:
                score += 0.12
        scored.append({"id": tag.id, "name": tag.name, "score": min(score, 0.99)})
    return sorted(scored, key=lambda x: x["score"], reverse=True)


def merge_path_bonus(
    model_scores: list[dict[str, Any]], package: Package, tags: list[Tag], path_bonus: float
) -> list[dict[str, Any]]:
    if path_bonus <= 0:
        return model_scores
    heuristic_by_id = {item["id"]: item["score"] for item in heuristic_scores(package, tags)}
    merged = []
    for item in model_scores:
        combined = min(float(item["score"]) + path_bonus * heuristic_by_id.get(item["id"], 0.0), 1.0)
        merged.append({"id": item["id"], "name": item["name"], "score": combined})
    return sorted(merged, key=lambda x: x["score"], reverse=True)


class ClipScorer:
    def __init__(self, model_name: str, model_cache: Path, tags: list[Tag]) -> None:
        import torch
        from transformers import CLIPModel, CLIPProcessor

        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tags = tags
        self.model = CLIPModel.from_pretrained(model_name, cache_dir=str(model_cache)).to(self.device)
        self.processor = CLIPProcessor.from_pretrained(model_name, cache_dir=str(model_cache))
        self.model.eval()
        self.prompts: list[str] = []
        self.prompt_to_tag: list[int] = []
        for tag_index, tag in enumerate(tags):
            for prompt in tag.prompts:
                self.prompts.append(prompt)
                self.prompt_to_tag.append(tag_index)

    def score(self, image_paths: list[Path]) -> list[dict[str, Any]]:
        images = [safe_open_image(path) for path in image_paths]
        images = [image for image in images if image is not None]
        if not images:
            return [{"id": tag.id, "name": tag.name, "score": 0.0} for tag in self.tags]

        tag_scores = self.torch.zeros(len(self.tags), dtype=self.torch.float32, device=self.device)
        tag_counts = self.torch.zeros(len(self.tags), dtype=self.torch.float32, device=self.device)
        with self.torch.no_grad():
            for image in images:
                inputs = self.processor(text=self.prompts, images=image, return_tensors="pt", padding=True)
                inputs = {key: value.to(self.device) for key, value in inputs.items()}
                outputs = self.model(**inputs)
                probs = outputs.logits_per_image.softmax(dim=1)[0]
                for prompt_index, prob in enumerate(probs):
                    tag_index = self.prompt_to_tag[prompt_index]
                    tag_scores[tag_index] += prob
                    tag_counts[tag_index] += 1

        scores = tag_scores / tag_counts.clamp_min(1)
        result = []
        for index, tag in enumerate(self.tags):
            result.append({"id": tag.id, "name": tag.name, "score": float(scores[index].detach().cpu())})
        return sorted(result, key=lambda x: x["score"], reverse=True)


def write_outputs(output_dir: Path, rows: list[dict[str, Any]], summary: dict[str, Any]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    json_path = output_dir / f"fwtag_results_{timestamp}.json"
    csv_path = output_dir / f"fwtag_results_{timestamp}.csv"
    latest_json = output_dir / "fwtag_results_latest.json"
    latest_csv = output_dir / "fwtag_results_latest.csv"

    payload = {"summary": summary, "packages": rows}
    json_text = json.dumps(payload, ensure_ascii=False, indent=2)
    json_path.write_text(json_text, encoding="utf-8")
    latest_json.write_text(json_text, encoding="utf-8")

    fieldnames = [
        "package_path",
        "image_count",
        "sample_count",
        "sample_images",
        "top_tags",
        "top_score",
        "backend",
        "seconds",
    ]
    for path in [csv_path, latest_csv]:
        with path.open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Read-only FunWestDoll NAS package tagger PoC.")
    parser.add_argument("--input", default=DEFAULT_INPUT, help="Read-only NAS input root.")
    parser.add_argument("--output", default=DEFAULT_OUTPUT, help="Output directory for CSV/JSON results.")
    parser.add_argument("--tags", default="config/tags.yaml", help="Tag config YAML.")
    parser.add_argument("--backend", choices=["clip", "heuristic"], default="clip")
    parser.add_argument("--model", default="openai/clip-vit-base-patch32")
    parser.add_argument("--model-cache", default=".models")
    parser.add_argument("--min-samples", type=int, default=5)
    parser.add_argument("--max-samples", type=int, default=10)
    parser.add_argument("--min-images", type=int, default=1)
    parser.add_argument("--max-packages", type=int, default=None)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--path-bonus", type=float, default=0.25, help="Boost tags found in folder names.")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    root = Path(args.input)
    output_dir = Path(args.output)
    tags = load_tags(Path(args.tags))

    if not root.exists():
        raise FileNotFoundError(f"Input path not found: {root}")
    if args.min_samples < 1 or args.max_samples < args.min_samples:
        raise ValueError("--max-samples must be greater than or equal to --min-samples")

    packages = discover_packages(root, min_images=args.min_images, max_packages=args.max_packages)
    scorer = None
    backend = args.backend
    if backend == "clip":
        scorer = ClipScorer(args.model, Path(args.model_cache), tags)

    rows: list[dict[str, Any]] = []
    started = time.time()
    for package in tqdm(packages, desc="Tagging packages"):
        package_started = time.time()
        samples = evenly_sample(package.images, args.min_samples, args.max_samples)
        if backend == "clip" and scorer is not None:
            scores = scorer.score(samples)
            scores = merge_path_bonus(scores, package, tags, args.path_bonus)
        else:
            scores = heuristic_scores(package, tags)
        top = scores[: args.top_k]
        rows.append(
            {
                "package_path": str(package.path),
                "image_count": len(package.images),
                "sample_count": len(samples),
                "sample_images": " | ".join(str(path) for path in samples),
                "top_tags": " | ".join(f"{item['name']}:{item['score']:.4f}" for item in top),
                "top_score": f"{top[0]['score']:.4f}" if top else "0.0000",
                "backend": backend,
                "seconds": f"{time.time() - package_started:.2f}",
            }
        )

    summary = {
        "input": str(root),
        "output": str(output_dir),
        "backend": backend,
        "package_count": len(packages),
        "min_samples": args.min_samples,
        "max_samples": args.max_samples,
        "total_seconds": round(time.time() - started, 2),
        "note": "Input directory is read-only by policy; this script writes only to the output directory.",
    }
    write_outputs(output_dir, rows, summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())3
