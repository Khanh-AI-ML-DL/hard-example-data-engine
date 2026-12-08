import json
from pathlib import Path

import yaml

from pipelines.qc import dataset_qc, experiment_qc, prelabel_qc
from pipelines.qc.rules import check_label_lines, iou_cxcywh

QC = yaml.safe_load(Path("configs/qc.yaml").read_text())
CLASSES = yaml.safe_load(Path("configs/classes.yaml").read_text())["names"]


def codes(lines):
    return sorted({i.code for i in check_label_lines(lines, 7, QC["labels"])})


def test_rules_detect_each_problem():
    assert codes(["0 0.5 0.5 0.2 0.2"]) == []
    assert codes(["0 0.5 0.5"]) == ["FORMAT"]
    assert codes(["x 0.5 0.5 0.2 0.2"]) == ["FORMAT"]
    assert codes(["9 0.5 0.5 0.2 0.2"]) == ["CLASS_ID"]
    assert codes(["0 0.5 0.5 1.2 0.2"]) == ["RANGE"]
    assert codes(["0 0.99 0.5 0.1 0.2"]) == ["RANGE"]          # vượt biên phải
    assert codes(["0 0.5 0.5 0.001 0.001"]) == ["TOO_SMALL"]
    assert codes(["0 0.5 0.5 0.2 0.2", "0 0.5 0.5 0.2 0.2"]) == ["DUPLICATE"]
    assert codes(["0 0.5 0.5 0.2 0.2", "1 0.5 0.5 0.2 0.2"]) == []  # khác lớp không trùng
    assert codes(["0 0.5 0.5 0.2 0.2 0.93"]) == []                  # có cột tin cậy


def test_severity_override():
    cfg = {**QC["labels"], "severity": {"DUPLICATE": "error"}}
    iss = check_label_lines(["0 0.5 0.5 0.2 0.2"] * 2, 7, cfg)
    assert iss[0].severity == "error"


def test_iou():
    assert abs(iou_cxcywh((0.5, 0.5, 0.2, 0.2), (0.5, 0.5, 0.2, 0.2)) - 1) < 1e-9
    assert iou_cxcywh((0.1, 0.1, 0.1, 0.1), (0.9, 0.9, 0.1, 0.1)) == 0


def _make_ds(root: Path):
    from PIL import Image
    for split, names in {"train": ["a", "b"], "val": ["c"]}.items():
        (root / "images" / split).mkdir(parents=True)
        (root / "labels" / split).mkdir(parents=True)
        for n in names:
            Image.new("RGB", (1280, 720)).save(root / "images" / split / f"{n}.jpg")
            (root / "labels" / split / f"{n}.txt").write_text("0 0.5 0.5 0.2 0.2\n")
    rows = "split,name,timeofday,weather,scene,n_boxes\n" + "\n".join(
        f"{s},{n},night,rainy,x,1" for s, n in [("train", "a"), ("train", "b"), ("val", "c")])
    (root / "manifest.csv").write_text(rows)


def test_dataset_qc_clean_and_broken(tmp_path: Path):
    _make_ds(tmp_path)
    ok = dataset_qc.run_qc(tmp_path, QC, CLASSES)
    assert ok["status"] == "pass", ok["issues"]
    # phá dữ liệu: thiếu nhãn, nhãn hỏng, rò rỉ tên, manifest lệch
    (tmp_path / "labels/train/a.txt").unlink()
    (tmp_path / "labels/train/b.txt").write_text("0 2 2 2 2\n")
    (tmp_path / "images/val/a.jpg").write_bytes(b"not an image")
    (tmp_path / "labels/val/a.txt").write_text("0 0.5 0.5 0.2 0.2\n")
    bad = dataset_qc.run_qc(tmp_path, QC, CLASSES)
    assert bad["status"] == "fail"
    for code in ("MISSING_LABEL", "RANGE", "IMAGE_CORRUPT", "LEAKAGE_NAME", "MANIFEST_MISSING"):
        assert code in bad["issues"], code


def test_slice_sizes():
    rows = [{"timeofday": "night"}] * 5 + [{"timeofday": "daytime"}] * 50
    out = dataset_qc.check_slice_sizes(rows, [{"timeofday": "night"}, {"timeofday": "daytime"}], 30)
    assert [o["slice"] for o in out] == [{"timeofday": "night"}]


def _cfg(i, **kw):
    base = {"id": i, "seed": 42, "model": "m", "epochs": 50, "imgsz": 640, "batch": 16,
            "hyp": {}, "data": {"synthetic_ratio": 0.2}}
    base.update(kw)
    return base


def test_fairness():
    must = QC["experiments"]["must_match"]
    good = {"E0": _cfg("E0", hyp={"mosaic": 0.0}), "E1": _cfg("E1"), "E2": _cfg("E2"), "E3": _cfg("E3")}
    assert experiment_qc.check_fairness(good, must) == []
    bad = {**good, "E3": _cfg("E3", epochs=100, data={"synthetic_ratio": 0.5})}
    c = [i.code for i in experiment_qc.check_fairness(bad, must)]
    assert c.count("UNFAIR_CONFIG") == 2


def _slice(m50, m5095, cond=None, n=100, per=None, ninst=None):
    return {"conditions": cond or {}, "n_images": n, "map50": m50, "map50_95": m5095,
            "per_class_ap50_95": per or {"car": m5095}, "n_instances": ninst or {"car": 10}}


def test_result_checks_and_regression():
    ok = {"experiment": "E0", "split": "val", "slices": {"all": _slice(0.6, 0.4)}}
    assert experiment_qc.check_result(ok, CLASSES) == []
    bad = {"experiment": "E0", "split": "val", "slices": {"all": _slice(0.3, 0.4),
           "x": _slice(1.5, 0.4)}}
    assert {i.code for i in experiment_qc.check_result(bad, CLASSES)} == {"METRIC_ORDER", "METRIC_RANGE"}
    assert experiment_qc.check_result({"experiment": "E0", "split": "val", "slices": {}}, CLASSES)[0].code == "NO_OVERALL"

    n = {"experiment": "E0", "split": "val",
         "slices": {"all": _slice(0.6, 0.4), "night": _slice(0.5, 0.30, {"timeofday": "night"})}}
    n2 = {"experiment": "E1", "split": "val",
          "slices": {"all": _slice(0.62, 0.42), "night": _slice(0.4, 0.20, {"timeofday": "night"})}}
    res = {("E0", "val"): n, ("E1", "val"): n2}
    reg = experiment_qc.check_regression(res, 0.01)
    assert len(reg) == 1 and "night" in reg[0].detail
    assert experiment_qc.check_split_discipline({("E0", "test"): n})[0].code == "TEST_BEFORE_VAL"
    assert experiment_qc.check_split_discipline(res) == []


def test_prelabel_qc(tmp_path: Path):
    pred, gold = tmp_path / "p", tmp_path / "g"
    pred.mkdir()
    gold.mkdir()
    (gold / "a.txt").write_text("0 0.5 0.5 0.2 0.2\n5 0.2 0.2 0.1 0.1\n")
    (pred / "a.txt").write_text("0 0.5 0.5 0.2 0.2 0.9\n3 0.8 0.8 0.1 0.1 0.5\n")  # 1 TP, 1 FP, 1 FN
    (pred / "extra.txt").write_text("0 0.5 0.5 0.2 0.2\n")
    r = prelabel_qc.evaluate(pred, gold, CLASSES, 0.5)
    assert r["overall"]["tp"] == 1 and r["overall"]["fp"] == 1 and r["overall"]["fn"] == 1
    assert r["n_pred_not_in_gold"] == 1 and r["per_class"]["car"]["f1"] == 1.0
