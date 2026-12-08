"""Từ kết quả cắt lát sinh Failure profile (JSON) làm đầu vào cho AI synthetic.

  python -m pipelines.eval.failure_profile --result results/E0_slices_val.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from pipelines.common import load_yaml


def build_failure_profile(result: dict, gap_threshold: float = 0.05, min_instances: int = 30,
                          top_k: int = 10) -> dict:
    slices = result["slices"]
    overall = slices["all"]
    ref_map = overall["map50_95"]
    weak: list[dict] = []
    insufficient: list[dict] = []

    for name, s in slices.items():
        if s.get("skipped"):
            insufficient.append({"slice": name, "n_images": s["n_images"]})
            continue
        is_all = name == "all"
        if not is_all:
            gap = ref_map - s["map50_95"]
            if gap >= gap_threshold:
                weak.append({"conditions": s["conditions"], "class": None, "ap": s["map50_95"],
                             "reference_ap": ref_map, "gap": round(gap, 4),
                             "n_images": s["n_images"],
                             "n_instances": sum(s["n_instances"].values())})
        for cls, ap in s["per_class_ap50_95"].items():
            n = s["n_instances"].get(cls, 0)
            if n < min_instances:
                continue
            ref = ref_map if is_all else overall["per_class_ap50_95"].get(cls)
            if ref is None:
                continue
            gap = ref - ap
            if gap >= gap_threshold:
                weak.append({"conditions": s["conditions"], "class": cls, "ap": ap,
                             "reference_ap": ref, "gap": round(gap, 4),
                             "n_images": s["n_images"], "n_instances": n})

    weak.sort(key=lambda e: e["gap"], reverse=True)
    return {
        "version": 1,
        "source_experiment": result["experiment"],
        "split": result["split"],
        "overall_map50_95": ref_map,
        "params": {"gap_threshold": gap_threshold, "min_instances": min_instances, "top_k": top_k},
        "weak_slices": weak[:top_k],
        "insufficient_slices": insufficient,
    }


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--result", required=True)
    ap.add_argument("--config", default="configs/eval.yaml")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    result = json.loads(Path(a.result).read_text())
    fp = build_failure_profile(result, **load_yaml(a.config)["failure_profile"])
    out = Path(a.out or f"configs/failure_profiles/{result['experiment']}.json")
    out.write_text(json.dumps(fp, indent=2, ensure_ascii=False))
    print(f"Đã ghi {out}")
    for e in fp["weak_slices"]:
        print(f"  gap={e['gap']:.3f}  {e['conditions'] or 'toàn bộ'}  lớp={e['class']}  AP={e['ap']:.3f}")


if __name__ == "__main__":
    main()
