from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import sqlite3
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
SIDECAR_NAME = ".fwtag_package.json"


@dataclass
class ContentTag:
    id: str
    category: str
    name: str
    prompts: list[str]


@dataclass
class Package:
    path: Path
    images: list[Path]


def now_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")


def package_id_for_path(root: Path, package_path: Path) -> str:
    try:
        relative = package_path.relative_to(root)
    except ValueError:
        relative = package_path
    normalized = str(relative).replace("\\", "/").strip("/").lower()
    digest = hashlib.sha1(normalized.encode("utf-8", errors="ignore")).hexdigest()[:16]
    return f"pkg_{digest}"


def package_signature(images: list[Path]) -> str:
    h = hashlib.sha1()
    h.update(str(len(images)).encode("ascii"))
    for image in images:
        try:
            stat = image.stat()
        except OSError:
            continue
        h.update(str(image.name).lower().encode("utf-8", errors="ignore"))
        h.update(str(stat.st_size).encode("ascii"))
        h.update(str(stat.st_mtime_ns).encode("ascii"))
    return h.hexdigest()


def path_relative_to(root: Path, path: Path) -> str:
    try:
        return str(path.relative_to(root))
    except ValueError:
        return str(path)


def load_tags(path: Path) -> list[ContentTag]:
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    tags: list[ContentTag] = []
    for item in data.get("tags", []):
        tags.append(
            ContentTag(
                id=item["id"],
                category=item.get("category", "other"),
                name=item["name"],
                prompts=list(item.get("prompts") or [item["name"]]),
            )
        )
    if not tags:
        raise ValueError(f"No tags found in {path}")
    return tags


def is_image(path: Path) -> bool:
    return path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS and path.name.lower() not in SKIP_NAMES


def discover_packages(root: Path, min_images: int, max_packages: int | None) -> list[Package]:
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


def discover_one_package(root: Path) -> list[Package]:
    images: list[Path] = []
    for current, dirs, files in os.walk(root):
        dirs[:] = [d for d in dirs if d.lower() not in SKIP_NAMES]
        current_path = Path(current)
        images.extend(current_path / name for name in files if is_image(current_path / name))
    return [Package(path=root, images=sorted(images, key=lambda p: str(p).lower()))] if images else []


def evenly_sample(items: list[Path], min_count: int, max_count: int) -> list[Path]:
    if len(items) <= max_count:
        return items
    target = min(max_count, max(min_count, 5))
    indexes = sorted({round(i * (len(items) - 1) / (target - 1)) for i in range(target)})
    return [items[i] for i in indexes]


def safe_open_image(path: Path) -> Image.Image | None:
    try:
        image = Image.open(path)
        image.load()
        return image.convert("RGB")
    except (OSError, UnidentifiedImageError):
        return None


class ClipContentScorer:
    def __init__(self, model_name: str, model_cache: Path, tags: list[ContentTag]) -> None:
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
                self.prompts.append(f"a photo of {prompt}")
                self.prompt_to_tag.append(tag_index)

        with self.torch.no_grad():
            text_inputs = self.processor(text=self.prompts, return_tensors="pt", padding=True, truncation=True)
            text_inputs = {key: value.to(self.device) for key, value in text_inputs.items()}
            text_features = self._as_tensor(self.model.get_text_features(**text_inputs))
            self.text_features = text_features / text_features.norm(dim=-1, keepdim=True)

    @staticmethod
    def _as_tensor(features: Any) -> Any:
        if hasattr(features, "pooler_output") and features.pooler_output is not None:
            return features.pooler_output
        if hasattr(features, "last_hidden_state"):
            return features.last_hidden_state[:, 0, :]
        return features

    def score_image(self, image_path: Path) -> list[dict[str, Any]]:
        image = safe_open_image(image_path)
        if image is None:
            return []
        with self.torch.no_grad():
            image_inputs = self.processor(images=image, return_tensors="pt")
            image_inputs = {key: value.to(self.device) for key, value in image_inputs.items()}
            image_features = self._as_tensor(self.model.get_image_features(**image_inputs))
            image_features = image_features / image_features.norm(dim=-1, keepdim=True)
            similarities = (image_features @ self.text_features.T)[0]

        best_by_tag = [-1.0 for _ in self.tags]
        for prompt_index, similarity in enumerate(similarities):
            tag_index = self.prompt_to_tag[prompt_index]
            best_by_tag[tag_index] = max(best_by_tag[tag_index], float(similarity.detach().cpu()))

        results = []
        for index, tag in enumerate(self.tags):
            results.append(
                {
                    "id": tag.id,
                    "category": tag.category,
                    "name": tag.name,
                    "score": best_by_tag[index],
                }
            )
        return sorted(results, key=lambda item: item["score"], reverse=True)


def select_image_tags(
    scores: list[dict[str, Any]], threshold: float, per_category: int, fallback_top: int
) -> list[dict[str, Any]]:
    selected: list[dict[str, Any]] = []
    category_counts: dict[str, int] = {}
    for item in scores:
        if item["score"] < threshold:
            continue
        count = category_counts.get(item["category"], 0)
        if count >= per_category:
            continue
        selected.append(item)
        category_counts[item["category"]] = count + 1
    if fallback_top > 0 and len(selected) < fallback_top:
        seen = {item["id"] for item in selected}
        for item in scores:
            if item["id"] not in seen:
                selected.append(item)
                seen.add(item["id"])
            if len(selected) >= fallback_top:
                break
    return selected


def aggregate_package(image_results: list[dict[str, Any]], tags: list[ContentTag], top_k: int) -> list[dict[str, Any]]:
    tag_data = {tag.id: {"id": tag.id, "category": tag.category, "name": tag.name, "scores": [], "hits": 0} for tag in tags}
    for image_result in image_results:
        for item in image_result["tags"]:
            entry = tag_data[item["id"]]
            entry["scores"].append(float(item["score"]))
            entry["hits"] += 1

    aggregated = []
    total_images = max(len(image_results), 1)
    for entry in tag_data.values():
        if not entry["scores"]:
            continue
        avg_score = sum(entry["scores"]) / len(entry["scores"])
        coverage = entry["hits"] / total_images
        package_score = avg_score * (0.65 + 0.35 * coverage)
        aggregated.append(
            {
                "id": entry["id"],
                "category": entry["category"],
                "name": entry["name"],
                "score": package_score,
                "coverage": coverage,
            }
        )
    return sorted(aggregated, key=lambda item: item["score"], reverse=True)[:top_k]


def filter_package_confidence(
    tags: list[dict[str, Any]],
    min_score: float,
    min_coverage: float,
    cautious_categories: set[str],
    cautious_extra_score: float,
    cautious_extra_coverage: float,
) -> list[dict[str, Any]]:
    filtered = []
    for item in tags:
        category = item.get("category", "")
        score = float(item.get("score", 0.0))
        coverage = float(item.get("coverage", 1.0))
        category_min_score = min_score + cautious_extra_score if category in cautious_categories else min_score
        category_min_coverage = min_coverage + cautious_extra_coverage if category in cautious_categories else min_coverage
        if score >= category_min_score and coverage >= category_min_coverage:
            filtered.append(item)
    return filtered


def format_tags(tags: list[dict[str, Any]]) -> str:
    return " | ".join(
        f"{item['id']}[{item.get('name', item['id'])}]({item['category']}):{item['score']:.3f}" for item in tags
    )


def parse_path_tags(package_path: Path, root: Path) -> list[dict[str, Any]]:
    text = str(package_path)
    lower = text.lower()
    tags: list[dict[str, Any]] = []

    def add(tag_id: str, category: str, score: float = 1.0) -> None:
        if not any(item["id"] == tag_id for item in tags):
            tags.append({"id": tag_id, "category": category, "name": tag_id, "score": score, "source": "path"})

    if "silicone" in lower or "硅胶" in text:
        add("material_silicone", "material")
    if "tpe" in lower:
        add("material_tpe", "material")
    if "torso" in lower:
        add("product_torso", "product_type")
    if "movable jaw" in lower or "movablejaw" in lower:
        add("movable_jaw", "feature")
    if "real skin texture" in lower or "全皮纹" in text or "皮纹" in text:
        add("real_skin_texture", "feature")
    if "white" in lower or "白" in text:
        add("skin_white", "skin")
    if "cherie" in lower:
        add("model_cherie", "model")
    if "eloise" in lower:
        add("model_eloise", "model")

    model_matches = re.findall(r"\b(?:fsd|fs|fd|fwd)[-_]?\d+[a-z]*\b", lower, flags=re.IGNORECASE)
    for match in model_matches:
        add(f"sku_{re.sub(r'[^a-z0-9]+', '_', match.lower()).strip('_')}", "sku")

    code_matches = re.findall(r"#\s*([a-z0-9]+)", lower, flags=re.IGNORECASE)
    for match in code_matches:
        add(f"code_{match.lower()}", "sku")

    size_matches = re.findall(r"\bfs?(\d{2,3})[-_ ]?([a-z])\b", lower, flags=re.IGNORECASE)
    for height, cup in size_matches:
        add(f"height_{height}cm", "body_spec")
        add(f"cup_{cup.lower()}", "body_spec")

    fs_body_matches = re.findall(r"\bfs(\d{2})\b", lower, flags=re.IGNORECASE)
    for body in fs_body_matches:
        add(f"body_fs{body}", "body_spec")

    ros_matches = re.findall(r"\bros\b", lower, flags=re.IGNORECASE)
    for _ in ros_matches:
        add("ros", "body_spec")

    date_matches = re.findall(r"\b(20\d{6})\b", lower)
    for date in date_matches:
        add(f"date_{date}", "date")

    try:
        relative_parts = package_path.relative_to(root).parts
    except ValueError:
        relative_parts = package_path.parts
    for part in relative_parts:
        normalized = re.sub(r"[^a-zA-Z0-9]+", "_", part).strip("_").lower()
        if normalized and len(normalized) >= 3:
            add(f"path_{normalized[:80]}", "path")

    return tags


def merge_package_tags(path_tags: list[dict[str, Any]], visual_tags: list[dict[str, Any]], top_k: int) -> list[dict[str, Any]]:
    visual_tags = filter_visual_conflicts(path_tags, visual_tags)
    by_id: dict[str, dict[str, Any]] = {}
    for item in path_tags + visual_tags:
        tag_id = item["id"]
        existing = by_id.get(tag_id)
        if existing is None or float(item["score"]) > float(existing["score"]):
            by_id[tag_id] = dict(item)
    merged = list(by_id.values())
    merged.sort(key=lambda item: (item.get("source") != "path", -float(item["score"])))
    return merged[:top_k]


def filter_visual_conflicts(path_tags: list[dict[str, Any]], visual_tags: list[dict[str, Any]]) -> list[dict[str, Any]]:
    path_ids = {item["id"] for item in path_tags}
    if "material_silicone" in path_ids:
        visual_tags = [item for item in visual_tags if item["id"] not in {"tpe_material", "material_tpe"}]
    if "material_tpe" in path_ids:
        visual_tags = [item for item in visual_tags if item["id"] not in {"silicone_material", "material_silicone"}]
    return visual_tags


def init_db(db_path: Path) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA foreign_keys=ON")
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS runs (
            run_id TEXT PRIMARY KEY,
            input_root TEXT NOT NULL,
            output_dir TEXT NOT NULL,
            model TEXT NOT NULL,
            started_at TEXT NOT NULL,
            finished_at TEXT,
            package_count INTEGER DEFAULT 0,
            tag_count INTEGER DEFAULT 0,
            total_seconds REAL DEFAULT 0
        );

        CREATE TABLE IF NOT EXISTS tags (
            tag_id TEXT PRIMARY KEY,
            category TEXT NOT NULL,
            name TEXT NOT NULL,
            prompts_json TEXT NOT NULL,
            updated_at TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS packages (
            package_id TEXT PRIMARY KEY,
            package_path TEXT NOT NULL UNIQUE,
            relative_path TEXT NOT NULL,
            image_count INTEGER NOT NULL,
            sample_count INTEGER NOT NULL,
            signature TEXT NOT NULL,
            backend TEXT NOT NULL,
            seconds REAL NOT NULL,
            sidecar_path TEXT,
            updated_at TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS package_tags (
            package_id TEXT NOT NULL,
            tag_id TEXT NOT NULL,
            category TEXT NOT NULL,
            name TEXT NOT NULL,
            score REAL NOT NULL,
            coverage REAL,
            source TEXT NOT NULL,
            rank INTEGER NOT NULL,
            updated_at TEXT NOT NULL,
            PRIMARY KEY (package_id, tag_id),
            FOREIGN KEY (package_id) REFERENCES packages(package_id) ON DELETE CASCADE
        );

        CREATE TABLE IF NOT EXISTS sampled_images (
            package_id TEXT NOT NULL,
            image_path TEXT NOT NULL,
            tags_json TEXT NOT NULL,
            PRIMARY KEY (package_id, image_path),
            FOREIGN KEY (package_id) REFERENCES packages(package_id) ON DELETE CASCADE
        );

        CREATE INDEX IF NOT EXISTS idx_package_tags_tag ON package_tags(tag_id);
        CREATE INDEX IF NOT EXISTS idx_package_tags_category ON package_tags(category);
        """
    )
    return conn


def sync_tag_catalog(conn: sqlite3.Connection, tags: list[ContentTag]) -> None:
    timestamp = now_iso()
    for tag in tags:
        conn.execute(
            """
            INSERT INTO tags (tag_id, category, name, prompts_json, updated_at)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(tag_id) DO UPDATE SET
                category=excluded.category,
                name=excluded.name,
                prompts_json=excluded.prompts_json,
                updated_at=excluded.updated_at
            """,
            (tag.id, tag.category, tag.name, json.dumps(tag.prompts, ensure_ascii=False), timestamp),
        )
    conn.commit()


def existing_signature(conn: sqlite3.Connection, package_id: str) -> str | None:
    row = conn.execute("SELECT signature FROM packages WHERE package_id = ?", (package_id,)).fetchone()
    return str(row[0]) if row else None


def write_package_to_db(
    conn: sqlite3.Connection,
    package_detail: dict[str, Any],
    root: Path,
    signature: str,
    seconds: float,
    sidecar_path: Path | None,
) -> None:
    timestamp = now_iso()
    package_id = package_detail["package_id"]
    package_path = Path(package_detail["package_path"])
    conn.execute(
        """
        INSERT INTO packages (
            package_id, package_path, relative_path, image_count, sample_count,
            signature, backend, seconds, sidecar_path, updated_at
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(package_id) DO UPDATE SET
            package_path=excluded.package_path,
            relative_path=excluded.relative_path,
            image_count=excluded.image_count,
            sample_count=excluded.sample_count,
            signature=excluded.signature,
            backend=excluded.backend,
            seconds=excluded.seconds,
            sidecar_path=excluded.sidecar_path,
            updated_at=excluded.updated_at
        """,
        (
            package_id,
            str(package_path),
            path_relative_to(root, package_path),
            int(package_detail["image_count"]),
            int(package_detail["sample_count"]),
            signature,
            "clip_content",
            seconds,
            str(sidecar_path) if sidecar_path else None,
            timestamp,
        ),
    )
    conn.execute("DELETE FROM package_tags WHERE package_id = ?", (package_id,))
    for rank, item in enumerate(package_detail["package_tags"], start=1):
        conn.execute(
            """
            INSERT INTO package_tags (
                package_id, tag_id, category, name, score, coverage, source, rank, updated_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                package_id,
                item["id"],
                item.get("category", ""),
                item.get("name", item["id"]),
                float(item.get("score", 0.0)),
                float(item["coverage"]) if "coverage" in item else None,
                item.get("source", "visual"),
                rank,
                timestamp,
            ),
        )
    conn.execute("DELETE FROM sampled_images WHERE package_id = ?", (package_id,))
    for image_result in package_detail["sampled_images"]:
        conn.execute(
            "INSERT INTO sampled_images (package_id, image_path, tags_json) VALUES (?, ?, ?)",
            (package_id, image_result["image_path"], json.dumps(image_result["tags"], ensure_ascii=False)),
        )
    conn.commit()


def write_tag_catalog(output_dir: Path, tags: list[ContentTag]) -> None:
    payload = {
        "updated_at": now_iso(),
        "tag_count": len(tags),
        "tags": [
            {"id": tag.id, "category": tag.category, "name": tag.name, "prompts": tag.prompts}
            for tag in tags
        ],
    }
    text = json.dumps(payload, ensure_ascii=False, indent=2)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "fwtag_content_tags_catalog_latest.json").write_text(text, encoding="utf-8")


def write_sidecar(package_path: Path, payload: dict[str, Any], sidecar_name: str) -> Path:
    sidecar_path = package_path / sidecar_name
    sidecar_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return sidecar_path


def write_outputs(output_dir: Path, package_rows: list[dict[str, Any]], details: list[dict[str, Any]], summary: dict[str, Any]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    payload = {"summary": summary, "packages": details}
    json_text = json.dumps(payload, ensure_ascii=False, indent=2)
    for path in [output_dir / f"fwtag_content_results_{timestamp}.json", output_dir / "fwtag_content_results_latest.json"]:
        path.write_text(json_text, encoding="utf-8")

    fieldnames = ["package_id", "package_path", "image_count", "sample_count", "path_tags", "visual_tags", "package_tags", "sample_images", "sidecar_path", "backend", "seconds"]
    for path in [output_dir / f"fwtag_content_results_{timestamp}.csv", output_dir / "fwtag_content_results_latest.csv"]:
        with path.open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(package_rows)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Read-only dense content tagger for FunWestDoll image packages.")
    parser.add_argument("--input", default=DEFAULT_INPUT)
    parser.add_argument("--output", default=DEFAULT_OUTPUT)
    parser.add_argument("--tags", default="config/content_tags.yaml")
    parser.add_argument("--model", default="openai/clip-vit-base-patch32")
    parser.add_argument("--model-cache", default=".models")
    parser.add_argument("--min-samples", type=int, default=5)
    parser.add_argument("--max-samples", type=int, default=10)
    parser.add_argument("--min-images", type=int, default=1)
    parser.add_argument("--max-packages", type=int, default=5)
    parser.add_argument("--threshold", type=float, default=0.215)
    parser.add_argument("--per-category", type=int, default=3)
    parser.add_argument("--fallback-top", type=int, default=0)
    parser.add_argument("--package-top-k", type=int, default=30)
    parser.add_argument("--package-min-score", type=float, default=0.225)
    parser.add_argument("--package-min-coverage", type=float, default=0.18)
    parser.add_argument("--cautious-extra-score", type=float, default=0.08)
    parser.add_argument("--cautious-extra-coverage", type=float, default=0.20)
    parser.add_argument("--as-one-package", action="store_true", help="Aggregate all recursive images under input as one package.")
    parser.add_argument("--db", default=None, help="SQLite index path. Defaults to <output>/fwtag_content_index.sqlite3.")
    parser.add_argument("--incremental", action="store_true", help="Skip packages whose image signature is already indexed.")
    parser.add_argument("--sidecar-name", default=SIDECAR_NAME, help="Per-folder JSON file name.")
    parser.add_argument("--no-sidecar", action="store_true", help="Do not write per-folder sidecar JSON files.")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    root = Path(args.input)
    output_dir = Path(args.output)
    tags = load_tags(Path(args.tags))
    if not root.exists():
        raise FileNotFoundError(f"Input path not found: {root}")

    packages = discover_one_package(root) if args.as_one_package else discover_packages(root, args.min_images, args.max_packages)
    db_path = Path(args.db) if args.db else output_dir / "fwtag_content_index.sqlite3"
    conn = init_db(db_path)
    run_id = time.strftime("run_%Y%m%d_%H%M%S")
    conn.execute(
        "INSERT INTO runs (run_id, input_root, output_dir, model, started_at, tag_count) VALUES (?, ?, ?, ?, ?, ?)",
        (run_id, str(root), str(output_dir), args.model, now_iso(), len(tags)),
    )
    conn.commit()
    sync_tag_catalog(conn, tags)
    write_tag_catalog(output_dir, tags)
    rows: list[dict[str, Any]] = []
    details: list[dict[str, Any]] = []
    skipped = 0
    started = time.time()
    package_jobs: list[tuple[Package, str, str]] = []

    for package in packages:
        package_id = package_id_for_path(root, package.path)
        signature = package_signature(package.images)
        if args.incremental and existing_signature(conn, package_id) == signature:
            skipped += 1
            continue
        package_jobs.append((package, package_id, signature))

    scorer = ClipContentScorer(args.model, Path(args.model_cache), tags) if package_jobs else None

    for package, package_id, signature in tqdm(package_jobs, desc="Content tagging packages"):
        package_started = time.time()
        samples = evenly_sample(package.images, args.min_samples, args.max_samples)
        image_results = []
        for image_path in samples:
            if scorer is None:
                continue
            scores = scorer.score_image(image_path)
            image_tags = select_image_tags(scores, args.threshold, args.per_category, args.fallback_top)
            image_results.append({"image_path": str(image_path), "tags": image_tags})

        package_tags = aggregate_package(image_results, tags, args.package_top_k)
        cautious_categories = {"cosplay", "symbol", "style"}
        package_tags = filter_package_confidence(
            package_tags,
            args.package_min_score,
            args.package_min_coverage,
            cautious_categories,
            args.cautious_extra_score,
            args.cautious_extra_coverage,
        )
        path_tags = parse_path_tags(package.path, root)
        package_tags = filter_visual_conflicts(path_tags, package_tags)
        merged_tags = merge_package_tags(path_tags, package_tags, args.package_top_k)
        seconds = time.time() - package_started
        sidecar_path = None
        detail = {
            "package_id": package_id,
            "package_path": str(package.path),
            "image_count": len(package.images),
            "sample_count": len(samples),
            "signature": signature,
            "updated_at": now_iso(),
            "path_tags": path_tags,
            "visual_tags": package_tags,
            "package_tags": merged_tags,
            "sampled_images": image_results,
        }
        if not args.no_sidecar:
            sidecar_path = write_sidecar(package.path, detail, args.sidecar_name)
            detail["sidecar_path"] = str(sidecar_path)
        write_package_to_db(conn, detail, root, signature, seconds, sidecar_path)
        rows.append(
            {
                "package_id": package_id,
                "package_path": str(package.path),
                "image_count": len(package.images),
                "sample_count": len(samples),
                "path_tags": format_tags(path_tags),
                "visual_tags": format_tags(package_tags),
                "package_tags": format_tags(merged_tags),
                "sample_images": " | ".join(str(path) for path in samples),
                "sidecar_path": str(sidecar_path) if sidecar_path else "",
                "backend": "clip_content",
                "seconds": f"{seconds:.2f}",
            }
        )
        details.append(detail)

    summary = {
        "input": str(root),
        "output": str(output_dir),
        "backend": "clip_content",
        "package_count": len(packages),
        "processed_count": len(details),
        "skipped_count": skipped,
        "tag_count": len(tags),
        "db": str(db_path),
        "min_samples": args.min_samples,
        "max_samples": args.max_samples,
        "total_seconds": round(time.time() - started, 2),
        "note": "Writes global CSV/JSON/SQLite outputs and optional per-folder sidecar JSON files.",
    }
    conn.execute(
        "UPDATE runs SET finished_at = ?, package_count = ?, total_seconds = ? WHERE run_id = ?",
        (now_iso(), len(details), summary["total_seconds"], run_id),
    )
    conn.commit()
    conn.close()
    write_outputs(output_dir, rows, details, summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
