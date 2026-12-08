"""QC bộ dữ liệu YOLO (thật hoặc synthetic): ảnh, nhãn, manifest, rò rỉ giữa các split.

  python -m pipelines.qc.dataset_qc --root data/processed/bdd_subset
  python -m pipelines.qc.dataset_qc --root data/synthetic/batch01 --no-manifest --strict
Thoát với mã 1 nếu có lỗi (error); với --strict, cảnh báo cũng làm thất bại.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

from pipelines.common import load_yaml
from pipelines.qc.rules import check_label_lines

IMG_EXT = {".jpg", ".jpeg", ".png"}
SPLITS = ("train", "val", "test")


def list_images(d: Path) -> dict[str, Path]:
    return {p.stem: p for p in sorted(d.iterdir()) if p.suffix.lower() in IMG_EXT} if d.exists() else {}


def check_slice_sizes(rows: list[dict], slices: list[dict], min_images: int) -> list[dict]:
    out = []
    for cond in slices:
        n = sum(all(r.get(k) == v for k, v in cond.items()) for r in rows)
        if n < min_images:
            out.append({"slice": cond, "n_images": n, "min_images": min_images})
    return out


class Collector:
    def __init__(self, max_examples: int):
        self.max = max_examples
        self.sev: dict[str, str] = {}
        self.count: Counter = Counter()
        self.examples: dict[str, list[dict]] = defaultdict(list)

    def add(self, code: str, severity: str, file: str, detail: str = "") -> None:
        self.sev[code] = severity
        self.count[code] += 1
        if len(self.examples[code]) < self.max:
            self.examples[code].append({"file": file, "detail": detail})


def run_qc(root: Path, qc_cfg: dict, class_names: list[str], use_manifest: bool = True,
           check_images: bool | None = None, do_hash: bool = False,
           eval_cfg: dict | None = None) -> dict:
    lab_cfg, ds_cfg = qc_cfg["labels"], qc_cfg["dataset"]
    check_images = ds_cfg["check_images"] if check_images is None else check_images
    col = Collector(ds_cfg["max_examples"])
    n_cls = len(class_names)
    stats = {"images": {}, "boxes": 0, "empty_labels": 0}
    class_counts: Counter = Counter()
    names_by_split: dict[str, set[str]] = {}
    hashes: dict[str, list[str]] = defaultdict(list)

    for split in SPLITS:
        imgs = list_images(root / "images" / split)
        if not imgs:
            continue
        names_by_split[split] = set(imgs)
        stats["images"][split] = len(imgs)
        lab_dir = root / "labels" / split
        for stem, img in imgs.items():
            if check_images:
                try:
                    from PIL import Image
                    with Image.open(img) as im:
                        size = im.size
                        im.verify()
                    exp = ds_cfg.get("expected_image_size")
                    if exp and list(size) != list(exp):
                        col.add("IMAGE_SIZE", "warning", f"{split}/{stem}", f"{size}")
                except Exception as e:
                    col.add("IMAGE_CORRUPT", "error", f"{split}/{stem}", str(e)[:80])
            if do_hash:
                hashes[hashlib.md5(img.read_bytes()).hexdigest()].append(f"{split}/{stem}")
            lp = lab_dir / f"{stem}.txt"
            if not lp.exists():
                col.add("MISSING_LABEL", "error", f"{split}/{stem}")
                continue
            lines = lp.read_text().splitlines()
            real = [x for x in lines if x.strip()]
            if not real:
                stats["empty_labels"] += 1
            stats["boxes"] += len(real)
            for ln in real:
                try:
                    class_counts[class_names[int(float(ln.split()[0]))]] += 1
                except (ValueError, IndexError):
                    pass
            for iss in check_label_lines(lines, n_cls, lab_cfg):
                col.add(iss.code, iss.severity, f"{split}/{stem}:{iss.line}", iss.detail)
        if lab_dir.exists():
            for p in lab_dir.glob("*.txt"):
                if p.stem not in imgs:
                    col.add("ORPHAN_LABEL", "warning", f"{split}/{p.stem}")

    total = sum(stats["images"].values())
    if total == 0:
        col.add("NO_IMAGES", "error", str(root), "Không tìm thấy ảnh trong images/<split>")
    elif stats["empty_labels"] / total > ds_cfg["empty_label_warn_rate"]:
        col.add("MANY_EMPTY", "warning", str(root),
                f"{stats['empty_labels']}/{total} ảnh không có hộp nào")

    splits = list(names_by_split)
    for i in range(len(splits)):
        for j in range(i + 1, len(splits)):
            for n in sorted(names_by_split[splits[i]] & names_by_split[splits[j]]):
                col.add("LEAKAGE_NAME", "error", n, f"{splits[i]} và {splits[j]}")
    for h, owners in hashes.items():
        if len(owners) > 1:
            across = len({o.split("/")[0] for o in owners}) > 1
            col.add("LEAKAGE_HASH" if across else "DUP_IMAGE",
                    "error" if across else "warning", owners[0], ", ".join(owners[:4]))

    insufficient: list[dict] = []
    mp = root / "manifest.csv"
    if use_manifest:
        if not mp.exists():
            col.add("NO_MANIFEST", "error", str(mp))
        else:
            with mp.open(encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            seen: dict[str, set[str]] = defaultdict(set)
            for r in rows:
                seen[r["split"]].add(r["name"])
            for split, names in names_by_split.items():
                for n in sorted(names - seen[split]):
                    col.add("MANIFEST_MISSING", "error", f"{split}/{n}")
                for n in sorted(seen[split] - names):
                    col.add("MANIFEST_EXTRA", "warning", f"{split}/{n}")
            for r in rows:
                lp = root / "labels" / r["split"] / f"{r['name']}.txt"
                if lp.exists():
                    n_real = sum(1 for x in lp.read_text().splitlines() if x.strip())
                    if str(n_real) != r["n_boxes"]:
                        col.add("MANIFEST_NBOXES", "error", f"{r['split']}/{r['name']}",
                                f"manifest={r['n_boxes']} thực tế={n_real}")
            if eval_cfg:
                ev = [r for r in rows if r["split"] == eval_cfg["split"]]
                insufficient = check_slice_sizes(ev, eval_cfg["slices"], eval_cfg["min_images"])
                for s in insufficient:
                    col.add("SLICE_TOO_SMALL", "warning", json.dumps(s["slice"], ensure_ascii=False),
                            f"{s['n_images']} < {s['min_images']} ảnh")

    errors = sum(c for k, c in col.count.items() if col.sev[k] == "error")
    warns = sum(c for k, c in col.count.items() if col.sev[k] == "warning")
    return {
        "root": str(root), "status": "fail" if errors else ("warn" if warns else "pass"),
        "n_errors": errors, "n_warnings": warns, "stats": stats,
        "class_counts": dict(class_counts),
        "issues": {k: {"severity": col.sev[k], "count": c, "examples": col.examples[k]}
                   for k, c in col.count.most_common()},
        "insufficient_slices": insufficient,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/processed/bdd_subset")
    ap.add_argument("--qc-config", default="configs/qc.yaml")
    ap.add_argument("--classes", default="configs/classes.yaml")
    ap.add_argument("--eval-config", default="configs/eval.yaml")
    ap.add_argument("--no-manifest", action="store_true")
    ap.add_argument("--no-image-check", action="store_true")
    ap.add_argument("--hash", action="store_true", help="Phát hiện ảnh trùng nội dung (chậm)")
    ap.add_argument("--strict", action="store_true", help="Cảnh báo cũng làm thất bại")
    ap.add_argument("--out", default="results/qc/dataset_qc.json")
    a = ap.parse_args(argv)

    res = run_qc(Path(a.root), load_yaml(a.qc_config), load_yaml(a.classes)["names"],
                 use_manifest=not a.no_manifest, check_images=False if a.no_image_check else None,
                 do_hash=a.hash, eval_cfg=None if a.no_manifest else load_yaml(a.eval_config))
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2, ensure_ascii=False))
    s = res["stats"]
    print(f"QC {res['status'].upper()}  ảnh={s['images']}  hộp={s['boxes']}  "
          f"lỗi={res['n_errors']}  cảnh báo={res['n_warnings']}")
    print("Hộp theo lớp:", res["class_counts"])
    for code, v in res["issues"].items():
        print(f"  [{v['severity']:7}] {code:16} x{v['count']}  vd: {v['examples'][0]['file']}")
    print(f"Chi tiết: {out}")
    return 1 if (res["n_errors"] or (a.strict and res["n_warnings"])) else 0


if __name__ == "__main__":
    raise SystemExit(main())
