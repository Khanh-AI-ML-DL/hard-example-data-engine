"""Kiểm tra nhanh cấu trúc BDD100K: số ảnh, số JSON, khớp tên, phân bố thuộc tính."""
from __future__ import annotations

import json
import random
from collections import Counter
from pathlib import Path

import yaml

SPLITS = ("train", "val", "test")


def main() -> None:
    cfg = yaml.safe_load(Path("configs/dataset.yaml").read_text())
    img_root, lbl_root = Path(cfg["raw"]["images"]), Path(cfg["raw"]["labels"])
    for p in (img_root, lbl_root):
        if not p.exists():
            raise SystemExit(f"Thiếu {p}. Chạy `make link-data` trước.")

    for split in SPLITS:
        imgs = {p.stem for p in (img_root / split).glob("*.jpg")}
        lbls = {p.stem for p in (lbl_root / split).glob("*.json")}
        print(f"[{split}] ảnh={len(imgs):>6}  json={len(lbls):>6}  khớp={len(imgs & lbls):>6}")

    train_json = sorted((lbl_root / "train").glob("*.json"))
    if not train_json:
        return
    sample = json.loads(train_json[0].read_text())
    print("\nKhóa cấp cao của 1 JSON mẫu:", list(sample.keys()))
    rng = random.Random(0)
    attrs: dict[str, Counter] = {"timeofday": Counter(), "weather": Counter(), "scene": Counter()}
    cats: Counter = Counter()
    for p in rng.sample(train_json, min(500, len(train_json))):
        d = json.loads(p.read_text())
        for k in attrs:
            attrs[k][d.get("attributes", {}).get(k, "?")] += 1
        objs = [o for f in d.get("frames", []) for o in f.get("objects", [])] or d.get("labels", [])
        cats.update(o.get("category", "?") for o in objs if "box2d" in o)
    print("\nPhân bố trên 500 ảnh train ngẫu nhiên:")
    for k, c in attrs.items():
        print(f"  {k}: {dict(c.most_common())}")
    print(f"  category (có box2d): {dict(cats.most_common())}")


if __name__ == "__main__":
    main()
