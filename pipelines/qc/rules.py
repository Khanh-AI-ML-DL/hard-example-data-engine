"""Quy tắc kiểm tra nhãn YOLO theo từng hộp. Dùng chung cho dữ liệu thật, synthetic, Verify."""
from __future__ import annotations

from dataclasses import asdict, dataclass

DEFAULT_SEVERITY = {
    "FORMAT": "error", "CLASS_ID": "error", "RANGE": "error",
    "TOO_SMALL": "warning", "ASPECT": "warning", "DUPLICATE": "warning", "TOO_MANY": "warning",
}
TOL = 1e-6


@dataclass
class Issue:
    code: str
    severity: str
    detail: str = ""
    line: int | None = None

    def to_dict(self) -> dict:
        return asdict(self)


def iou_cxcywh(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ax1, ay1, ax2, ay2 = a[0] - a[2] / 2, a[1] - a[3] / 2, a[0] + a[2] / 2, a[1] + a[3] / 2
    bx1, by1, bx2, by2 = b[0] - b[2] / 2, b[1] - b[3] / 2, b[0] + b[2] / 2, b[1] + b[3] / 2
    iw = max(0.0, min(ax2, bx2) - max(ax1, bx1))
    ih = max(0.0, min(ay2, by2) - max(ay1, by1))
    inter = iw * ih
    union = a[2] * a[3] + b[2] * b[3] - inter
    return inter / union if union > 0 else 0.0


def parse_line(line: str) -> tuple[int, float, float, float, float] | None:
    parts = line.split()
    if len(parts) not in (5, 6):
        return None
    try:
        vals = [float(p) for p in parts]
    except ValueError:
        return None
    if vals[0] != int(vals[0]):
        return None
    return int(vals[0]), vals[1], vals[2], vals[3], vals[4]


def check_label_lines(lines: list[str], n_classes: int, cfg: dict) -> list[Issue]:
    sev = {**DEFAULT_SEVERITY, **(cfg.get("severity") or {})}
    w_img, h_img = cfg.get("image_size", [1280, 720])
    min_px = cfg.get("min_box_px", 6)
    max_aspect = cfg.get("max_aspect", 12)
    dup_iou = cfg.get("dup_iou", 0.9)
    max_boxes = cfg.get("max_boxes_per_image", 120)

    issues: list[Issue] = []
    valid: list[tuple[int, tuple[float, float, float, float], int]] = []
    rows = [(i, ln) for i, ln in enumerate(lines, 1) if ln.strip()]
    if len(rows) > max_boxes:
        issues.append(Issue("TOO_MANY", sev["TOO_MANY"], f"{len(rows)} hộp > {max_boxes}"))
    for i, ln in rows:
        p = parse_line(ln)
        if p is None:
            issues.append(Issue("FORMAT", sev["FORMAT"], ln[:60], i))
            continue
        c, cx, cy, w, h = p
        if not 0 <= c < n_classes:
            issues.append(Issue("CLASS_ID", sev["CLASS_ID"], f"id={c}", i))
            continue
        bad = (w <= 0 or h <= 0 or any(not (-TOL <= v <= 1 + TOL) for v in (cx, cy, w, h))
               or cx - w / 2 < -TOL or cy - h / 2 < -TOL
               or cx + w / 2 > 1 + TOL or cy + h / 2 > 1 + TOL)
        if bad:
            issues.append(Issue("RANGE", sev["RANGE"], ln[:60], i))
            continue
        pw, ph = w * w_img, h * h_img
        if min(pw, ph) < min_px:
            issues.append(Issue("TOO_SMALL", sev["TOO_SMALL"], f"{pw:.1f}x{ph:.1f}px", i))
        if max(pw / ph, ph / pw) > max_aspect:
            issues.append(Issue("ASPECT", sev["ASPECT"], f"{pw:.1f}x{ph:.1f}px", i))
        valid.append((c, (cx, cy, w, h), i))
    for a in range(len(valid)):
        for b in range(a + 1, len(valid)):
            if valid[a][0] == valid[b][0] and iou_cxcywh(valid[a][1], valid[b][1]) >= dup_iou:
                issues.append(Issue("DUPLICATE", sev["DUPLICATE"],
                                    f"dòng {valid[a][2]} và {valid[b][2]}", valid[b][2]))
    return issues
