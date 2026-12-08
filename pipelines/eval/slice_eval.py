"""mAP tổng và mAP theo lát cắt (đêm, mưa, sương, cảnh...) dựa trên manifest.csv.

  python -m pipelines.eval.slice_eval --exp E0 --weights runs/E0/weights/best.pt
Kết quả: results/<EXP>_slices_<split>.json
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import yaml

from pipelines.common import load_yaml, pick_device


def slice_name(cond: dict) -> str:
    return "&".join(f"{k}={v}" for k, v in sorted(cond.items())) or "all"


def read_manifest(path: str | Path, split: str) -> list[dict]:
    with Path(path).open(encoding="utf-8") as f:
        return [r for r in csv.DictReader(f) if r["split"] == split]


def select(rows: list[dict], cond: dict) -> list[str]:
    return [r["name"] for r in rows if all(r.get(k) == v for k, v in cond.items())]


def count_instances(label_dir: Path, names: list[str], class_names: list[str]) -> dict[str, int]:
    counts = dict.fromkeys(class_names, 0)
    for n in names:
        p = label_dir / f"{n}.txt"
        if not p.exists():
            continue
        for line in p.read_text().splitlines():
            if line.strip():
                counts[class_names[int(line.split()[0])]] += 1
    return counts


def evaluate_slice(model, data_cfg: dict, img_root: Path, names: list[str], tmp: Path,
                   split: str, imgsz: int, batch: int, device: str, class_names: list[str]):
    tmp.mkdir(parents=True, exist_ok=True)
    txt = tmp / "images.txt"
    txt.write_text("\n".join(str(img_root / split / f"{n}.jpg") for n in names) + "\n")
    cfg = {"path": data_cfg["path"], "train": str(txt), "val": str(txt), "names": data_cfg["names"]}
    ypath = tmp / "slice.yaml"
    ypath.write_text(yaml.safe_dump(cfg, allow_unicode=True))
    m = model.val(data=str(ypath), split="val", imgsz=imgsz, batch=batch, device=device,
                  plots=False, verbose=False, project=str(tmp / "val"), name="v", exist_ok=True)
    per_class = {}
    for idx, ap in zip(m.box.ap_class_index, m.box.all_ap, strict=False):
        per_class[class_names[int(idx)]] = float(ap.mean())
    return {"map50": float(m.box.map50), "map50_95": float(m.box.map),
            "per_class_ap50_95": per_class}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--split", default=None, help="val (mặc định) hoặc test")
    ap.add_argument("--config", default="configs/eval.yaml")
    ap.add_argument("--out-dir", default="results")
    ap.add_argument("--device", default=None)
    a = ap.parse_args(argv)

    cfg = load_yaml(a.config)
    split = a.split or cfg["split"]
    exp = load_yaml(f"configs/experiments/{a.exp}.yaml")
    data_cfg = load_yaml(exp["data"]["real"])
    root = Path(a.data_root).absolute() if a.data_root else Path(data_cfg["path"])
    data_cfg["path"] = str(root)
    class_names = [data_cfg["names"][i] for i in sorted(data_cfg["names"])]
    rows = read_manifest(root / "manifest.csv", split)
    device = a.device or pick_device()

    from ultralytics import YOLO

    model = YOLO(a.weights)
    result = {"experiment": a.exp, "split": split, "weights": a.weights, "slices": {}}
    conds = [{}] + cfg["slices"]
    for cond in conds:
        name = slice_name(cond)
        names = select(rows, cond)
        entry = {"conditions": cond, "n_images": len(names),
                 "n_instances": count_instances(root / "labels" / split, names, class_names)}
        if len(names) < cfg["min_images"]:
            entry["skipped"] = True
            print(f"[bỏ qua] {name}: chỉ {len(names)} ảnh")
        else:
            entry.update(evaluate_slice(model, data_cfg, root / "images", names,
                                        Path(a.out_dir) / "_tmp" / name.replace("/", "_"),
                                        split, cfg["imgsz"], cfg["batch"], device, class_names))
            print(f"[{name}] n={len(names)} mAP50-95={entry['map50_95']:.3f}")
        result["slices"][name] = entry

    out = Path(a.out_dir) / f"{a.exp}_slices_{split}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, ensure_ascii=False))
    print(f"Đã ghi {out}")


if __name__ == "__main__":
    main()
