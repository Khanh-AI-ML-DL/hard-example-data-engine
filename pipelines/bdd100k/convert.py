"""BDD100K (JSON theo từng ảnh) -> tập con YOLO txt + manifest.csv + data.yaml.

Chạy: python -m pipelines.bdd100k.convert [--config configs/dataset.yaml]
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import random
import shutil
from collections import defaultdict
from pathlib import Path

import yaml
from tqdm import tqdm

IMG_W, IMG_H = 1280, 720


def load_class_map(path: Path) -> dict[str, int]:
    names = yaml.safe_load(path.read_text())["names"]
    return {n: i for i, n in enumerate(names)}


def parse_label(data: dict) -> tuple[dict, list[dict]]:
    """Trả về (attributes ảnh, danh sách object) cho cả định dạng frames và labels."""
    objs = [o for f in data.get("frames", []) for o in f.get("objects", [])]
    if not objs:
        objs = data.get("labels", [])
    return data.get("attributes", {}) or {}, objs


def to_yolo(objs: list[dict], class_map: dict[str, int], w: int = IMG_W, h: int = IMG_H):
    lines: list[str] = []
    for o in objs:
        cat, box = o.get("category"), o.get("box2d")
        if cat not in class_map or not box:
            continue
        x1, x2 = sorted((max(0.0, box["x1"]), min(float(w), box["x2"])))
        y1, y2 = sorted((max(0.0, box["y1"]), min(float(h), box["y2"])))
        if x2 - x1 < 1 or y2 - y1 < 1:
            continue
        cx, cy = (x1 + x2) / 2 / w, (y1 + y2) / 2 / h
        lines.append(f"{class_map[cat]} {cx:.6f} {cy:.6f} {(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}")
    return lines


def round_robin_sample(items: list[dict], n: int, keys: list[str], rng: random.Random) -> list[dict]:
    """Lấy luân phiên giữa các nhóm để nhóm hiếm được đại diện nhiều hơn."""
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for it in items:
        groups[tuple(it[k] for k in keys)].append(it)
    for g in groups.values():
        rng.shuffle(g)
    order = sorted(groups)
    picked: list[dict] = []
    while len(picked) < n and any(groups.values()):
        for k in order:
            if groups[k] and len(picked) < n:
                picked.append(groups[k].pop())
    return picked


def scan_split(lbl_dir: Path, img_dir: Path) -> list[dict]:
    rows = []
    for p in sorted(lbl_dir.glob("*.json")):
        img = img_dir / f"{p.stem}.jpg"
        if not img.exists():
            continue
        attrs, objs = parse_label(json.loads(p.read_text()))
        rows.append({
            "name": p.stem, "json": p, "img": img,
            "timeofday": attrs.get("timeofday", "undefined"),
            "weather": attrs.get("weather", "undefined"),
            "scene": attrs.get("scene", "undefined"),
            "objs": objs,
        })
    return rows


def place(src: Path, dst: Path, link: bool) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    if link:
        os.symlink(src.resolve(), dst)
    else:
        shutil.copy2(src, dst)


def run(cfg: dict, classes_path: Path) -> Path:
    rng = random.Random(cfg["seed"])
    class_map = load_class_map(classes_path)
    raw_i, raw_l = Path(cfg["raw"]["images"]), Path(cfg["raw"]["labels"])
    out = Path(cfg["output"])
    keys, link = cfg["stratify_by"], cfg["link_images"]
    sub = cfg["subset"]

    train_pool = scan_split(raw_l / "train", raw_i / "train")
    val_pool = scan_split(raw_l / "val", raw_i / "val")
    train = round_robin_sample(train_pool, sub["train"], keys, rng)
    val_all = round_robin_sample(val_pool, sub["val"] + sub["test"], keys, rng)
    rng.shuffle(val_all)
    chosen = {"train": train, "val": val_all[: sub["val"]], "test": val_all[sub["val"]:]}

    out.mkdir(parents=True, exist_ok=True)
    manifest = out / "manifest.csv"
    with manifest.open("w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(["split", "name", "timeofday", "weather", "scene", "n_boxes"])
        for split, rows in chosen.items():
            for r in tqdm(rows, desc=split):
                lines = to_yolo(r["objs"], class_map)
                lab = out / "labels" / split / f"{r['name']}.txt"
                lab.parent.mkdir(parents=True, exist_ok=True)
                lab.write_text("\n".join(lines) + ("\n" if lines else ""))
                place(r["img"], out / "images" / split / f"{r['name']}.jpg", link)
                wr.writerow([split, r["name"], r["timeofday"], r["weather"], r["scene"], len(lines)])

    data_yaml = {
        "path": str(out.resolve()), "train": "images/train", "val": "images/val",
        "test": "images/test", "names": {i: n for n, i in class_map.items()},
    }
    (out / "data.yaml").write_text(yaml.safe_dump(data_yaml, sort_keys=False, allow_unicode=True))
    print(f"Xong: {out}  (train={len(chosen['train'])}, val={len(chosen['val'])}, "
          f"test={len(chosen['test'])})")
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/dataset.yaml")
    ap.add_argument("--classes", default="configs/classes.yaml")
    a = ap.parse_args(argv)
    run(yaml.safe_load(Path(a.config).read_text()), Path(a.classes))


if __name__ == "__main__":
    main()
