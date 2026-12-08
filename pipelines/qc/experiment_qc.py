"""QC thí nghiệm: tính công bằng giữa E0–E5, số liệu hợp lý, kỷ luật val/test, tụt lát.

  python -m pipelines.qc.experiment_qc
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from pipelines.common import load_yaml
from pipelines.qc.rules import Issue


def check_fairness(cfgs: dict[str, dict], must_match: list[str]) -> list[Issue]:
    out: list[Issue] = []
    ids = sorted(cfgs)
    for key in must_match:
        vals = {i: cfgs[i].get(key) for i in ids}
        if len({json.dumps(v) for v in vals.values()}) > 1:
            out.append(Issue("UNFAIR_CONFIG", "error", f"'{key}' khác nhau giữa các E: {vals}"))
    aug_on = [i for i in ids if i != "E0" and i in cfgs]
    hyps = {json.dumps(cfgs[i].get("hyp") or {}, sort_keys=True) for i in aug_on}
    if len(hyps) > 1:
        out.append(Issue("UNFAIR_CONFIG", "error", "E1..E5 phải dùng cùng augmentation (hyp)"))
    if "E0" in cfgs and "E1" in cfgs and cfgs["E0"].get("hyp") == cfgs["E1"].get("hyp"):
        out.append(Issue("NO_ABLATION", "warning", "E0 và E1 có cùng hyp, không có khác biệt augmentation"))
    if "E2" in cfgs and "E3" in cfgs:
        r2 = cfgs["E2"]["data"].get("synthetic_ratio")
        r3 = cfgs["E3"]["data"].get("synthetic_ratio")
        if r2 != r3:
            out.append(Issue("UNFAIR_CONFIG", "error",
                             f"E2 và E3 phải cùng tỉ lệ synthetic (E2={r2}, E3={r3})"))
    return out


def _in01(x) -> bool:
    return isinstance(x, (int, float)) and not math.isnan(x) and 0 <= x <= 1


def check_result(result: dict, class_names: list[str]) -> list[Issue]:
    out: list[Issue] = []
    tag = f"{result.get('experiment')}/{result.get('split')}"
    sl = result.get("slices", {})
    if "all" not in sl or sl["all"].get("skipped"):
        return [Issue("NO_OVERALL", "error", f"{tag}: thiếu lát 'all'")]
    for name, s in sl.items():
        if s.get("skipped"):
            continue
        m50, m5095 = s.get("map50"), s.get("map50_95")
        if not (_in01(m50) and _in01(m5095)):
            out.append(Issue("METRIC_RANGE", "error", f"{tag}/{name}: mAP ngoài [0,1] hoặc NaN"))
            continue
        if m50 + 1e-6 < m5095:
            out.append(Issue("METRIC_ORDER", "error", f"{tag}/{name}: mAP50 < mAP50-95"))
        for c, ap in s.get("per_class_ap50_95", {}).items():
            if c not in class_names:
                out.append(Issue("UNKNOWN_CLASS", "error", f"{tag}/{name}: lớp '{c}'"))
            elif not _in01(ap):
                out.append(Issue("METRIC_RANGE", "error", f"{tag}/{name}/{c}: AP={ap}"))
            elif s["n_instances"].get(c, 0) == 0:
                out.append(Issue("AP_WITHOUT_GT", "warning", f"{tag}/{name}/{c}: có AP nhưng 0 hộp"))
    if sl["all"].get("map50_95") == 0:
        out.append(Issue("ALL_ZERO", "warning", f"{tag}: mAP tổng = 0, kiểm tra nhãn/đường dẫn"))
    return out


def check_split_discipline(results: dict[tuple[str, str], dict]) -> list[Issue]:
    return [Issue("TEST_BEFORE_VAL", "error", f"{e}: có kết quả test nhưng chưa có kết quả val")
            for (e, sp) in results if sp == "test" and (e, "val") not in results]


def check_regression(results: dict[tuple[str, str], dict], tol: float) -> list[Issue]:
    out: list[Issue] = []
    for split in {sp for _, sp in results}:
        exps = sorted(e for e, sp in results if sp == split)
        for prev, cur in zip(exps, exps[1:], strict=False):
            a, b = results[(prev, split)]["slices"], results[(cur, split)]["slices"]
            for name in a:
                sa, sb = a[name], b.get(name)
                if not sb or sa.get("skipped") or sb.get("skipped"):
                    continue
                drop = sa["map50_95"] - sb["map50_95"]
                if drop > tol:
                    out.append(Issue("REGRESSION", "warning",
                                     f"{split}: {cur} thấp hơn {prev} {drop:.3f} ở lát '{name}'"))
    return out


def check_failure_profile(fp: dict, class_names: list[str]) -> list[Issue]:
    out: list[Issue] = []
    for k in ("version", "source_experiment", "weak_slices"):
        if k not in fp:
            out.append(Issue("PROFILE_SCHEMA", "error", f"thiếu khóa '{k}'"))
    for e in fp.get("weak_slices", []):
        if e.get("class") not in (None, *class_names):
            out.append(Issue("PROFILE_CLASS", "error", f"lớp lạ: {e.get('class')}"))
        if e.get("gap", 0) < 0:
            out.append(Issue("PROFILE_GAP", "error", "gap âm"))
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--qc-config", default="configs/qc.yaml")
    ap.add_argument("--classes", default="configs/classes.yaml")
    ap.add_argument("--out", default="results/qc/experiment_qc.json")
    a = ap.parse_args(argv)
    qc, names = load_yaml(a.qc_config), load_yaml(a.classes)["names"]

    cfgs = {c["id"]: c for c in (load_yaml(p) for p in sorted(Path("configs/experiments").glob("E*.yaml")))}
    results: dict[tuple[str, str], dict] = {}
    for p in sorted(Path("results").glob("E*_slices_*.json")):
        r = json.loads(p.read_text())
        results[(r["experiment"], r["split"])] = r

    issues = check_fairness(cfgs, qc["experiments"]["must_match"])
    for r in results.values():
        issues += check_result(r, names)
    issues += check_split_discipline(results)
    issues += check_regression(results, qc["experiments"]["regression_tol"])
    for p in sorted(Path("configs/failure_profiles").glob("E*.json")):
        issues += check_failure_profile(json.loads(p.read_text()), names)

    n_err = sum(i.severity == "error" for i in issues)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"experiments": sorted(cfgs), "results": [f"{e}/{s}" for e, s in results],
                               "n_errors": n_err, "n_warnings": len(issues) - n_err,
                               "issues": [i.to_dict() for i in issues]}, indent=2, ensure_ascii=False))
    print(f"Experiment QC: cấu hình={len(cfgs)} kết quả={len(results)} lỗi={n_err} "
          f"cảnh báo={len(issues) - n_err}")
    for i in issues:
        print(f"  [{i.severity:7}] {i.code}: {i.detail}")
    return 1 if n_err else 0


if __name__ == "__main__":
    raise SystemExit(main())
