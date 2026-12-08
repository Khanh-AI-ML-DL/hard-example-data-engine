"""Độ chính xác nhãn tự động so với gold set (precision/recall/F1 theo IoU).
Đây là số liệu cho giả thuyết H2: nhãn "tự chấp nhận" có đủ tin cậy không.

  python -m pipelines.qc.prelabel_qc --pred data/prelabel/auto_accept/labels --gold data/gold/labels
Nhãn dự đoán có thể có cột thứ 6 (độ tin cậy), được bỏ qua.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from pipelines.common import load_yaml
from pipelines.qc.rules import iou_cxcywh, parse_line


def read_boxes(path: Path) -> list[tuple[int, tuple[float, float, float, float]]]:
    if not path.exists():
        return []
    out = []
    for ln in path.read_text().splitlines():
        p = parse_line(ln) if ln.strip() else None
        if p:
            out.append((p[0], p[1:]))
    return out


def match_image(pred: list, gold: list, iou_thr: float) -> dict[int, list[int]]:
    """Ghép tham lam theo IoU giảm dần, cùng lớp. Trả về {lớp: [TP, FP, FN]}."""
    pairs = sorted(((iou_cxcywh(p[1], g[1]), i, j) for i, p in enumerate(pred)
                    for j, g in enumerate(gold) if p[0] == g[0]), reverse=True)
    used_p: set[int] = set()
    used_g: set[int] = set()
    res: dict[int, list[int]] = defaultdict(lambda: [0, 0, 0])
    for iou, i, j in pairs:
        if iou < iou_thr:
            break
        if i in used_p or j in used_g:
            continue
        used_p.add(i)
        used_g.add(j)
        res[pred[i][0]][0] += 1
    for i, p in enumerate(pred):
        if i not in used_p:
            res[p[0]][1] += 1
    for j, g in enumerate(gold):
        if j not in used_g:
            res[g[0]][2] += 1
    return res


def prf(tp: int, fp: int, fn: int) -> dict:
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return {"precision": round(p, 4), "recall": round(r, 4),
            "f1": round(2 * p * r / (p + r), 4) if p + r else 0.0, "tp": tp, "fp": fp, "fn": fn}


def evaluate(pred_dir: Path, gold_dir: Path, class_names: list[str], iou_thr: float) -> dict:
    gold_stems = {p.stem for p in gold_dir.glob("*.txt")}
    pred_stems = {p.stem for p in pred_dir.glob("*.txt")}
    stems = sorted(gold_stems & pred_stems)
    tot: dict[int, list[int]] = defaultdict(lambda: [0, 0, 0])
    for s in stems:
        for c, (tp, fp, fn) in match_image(read_boxes(pred_dir / f"{s}.txt"),
                                           read_boxes(gold_dir / f"{s}.txt"), iou_thr).items():
            tot[c][0] += tp
            tot[c][1] += fp
            tot[c][2] += fn
    allv = [sum(v[k] for v in tot.values()) for k in range(3)]
    return {"iou": iou_thr, "n_images_evaluated": len(stems),
            "n_pred_not_in_gold": len(pred_stems - gold_stems),
            "n_gold_without_pred": len(gold_stems - pred_stems),
            "overall": prf(*allv),
            "per_class": {class_names[c]: prf(*v) for c, v in sorted(tot.items())}}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", required=True)
    ap.add_argument("--gold", required=True)
    ap.add_argument("--qc-config", default="configs/qc.yaml")
    ap.add_argument("--classes", default="configs/classes.yaml")
    ap.add_argument("--out", default="results/qc/prelabel_qc.json")
    a = ap.parse_args(argv)
    cfg = load_yaml(a.qc_config)["prelabel"]
    res = evaluate(Path(a.pred), Path(a.gold), load_yaml(a.classes)["names"], cfg["iou"])
    res["target_f1"] = cfg["autoaccept_min_f1"]
    res["status"] = "pass" if res["n_images_evaluated"] and res["overall"]["f1"] >= cfg["autoaccept_min_f1"] else "fail"
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2, ensure_ascii=False))
    o = res["overall"]
    print(f"Pre-label QC {res['status'].upper()}: ảnh={res['n_images_evaluated']} "
          f"P={o['precision']} R={o['recall']} F1={o['f1']} (mục tiêu {cfg['autoaccept_min_f1']})")
    return 0 if res["status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
