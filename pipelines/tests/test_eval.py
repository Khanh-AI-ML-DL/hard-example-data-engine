from pathlib import Path

import yaml

from pipelines.common import write_data_yaml
from pipelines.eval import failure_profile as fp
from pipelines.eval import slice_eval as se
from pipelines.train.train_yolo import build_train_args

ROWS = [
    {"split": "val", "name": "a", "timeofday": "night", "weather": "rainy", "scene": "x"},
    {"split": "val", "name": "b", "timeofday": "night", "weather": "clear", "scene": "x"},
    {"split": "val", "name": "c", "timeofday": "daytime", "weather": "rainy", "scene": "x"},
]


def test_slice_name_and_select():
    assert se.slice_name({}) == "all"
    assert se.slice_name({"weather": "rainy", "timeofday": "night"}) == "timeofday=night&weather=rainy"
    assert se.select(ROWS, {"timeofday": "night", "weather": "rainy"}) == ["a"]


def test_count_instances(tmp_path: Path):
    (tmp_path / "a.txt").write_text("0 0.5 0.5 0.1 0.1\n5 0.5 0.5 0.1 0.1\n5 0.2 0.2 0.1 0.1\n")
    c = se.count_instances(tmp_path, ["a", "missing"], ["car", "b", "c", "d", "e", "motor"])
    assert c["car"] == 1 and c["motor"] == 2


def _slice(cond, n_img, m, per_class, n_inst):
    return {"conditions": cond, "n_images": n_img, "map50_95": m,
            "per_class_ap50_95": per_class, "n_instances": n_inst}


def test_failure_profile():
    res = {"experiment": "E0", "split": "val", "slices": {
        "all": _slice({}, 1000, 0.40, {"car": 0.6, "motor": 0.4}, {"car": 900, "motor": 300}),
        "timeofday=night": _slice({"timeofday": "night"}, 100, 0.30,
                                  {"car": 0.55, "motor": 0.15}, {"car": 80, "motor": 40}),
        "weather=foggy": {"conditions": {"weather": "foggy"}, "n_images": 5, "skipped": True,
                          "n_instances": {}},
    }}
    out = fp.build_failure_profile(res, gap_threshold=0.05, min_instances=30)
    top = out["weak_slices"][0]
    assert top["class"] == "motor" and top["conditions"] == {"timeofday": "night"}
    assert abs(top["gap"] - 0.25) < 1e-6
    assert any(e["class"] is None and e["gap"] == 0.1 for e in out["weak_slices"])
    assert out["insufficient_slices"] == [{"slice": "weather=foggy", "n_images": 5}]


def test_write_data_yaml_rewrites_path(tmp_path: Path):
    src = tmp_path / "d.yaml"
    src.write_text(yaml.safe_dump({"path": "/mac/path", "train": "images/train"}))
    out = write_data_yaml(src, tmp_path / "o" / "d.yaml", "/content/bdd_subset")
    assert yaml.safe_load(out.read_text())["path"] == "/content/bdd_subset"


def test_build_train_args_e0_disables_augmentation():
    exp = yaml.safe_load(Path("configs/experiments/E0.yaml").read_text())
    a = build_train_args(exp, Path("d.yaml"), Path("runs"), "cpu", epochs=1, fraction=0.1)
    assert a["epochs"] == 1 and a["fraction"] == 0.1 and a["mosaic"] == 0.0 and a["seed"] == 42
    e1 = yaml.safe_load(Path("configs/experiments/E1.yaml").read_text())
    assert "mosaic" not in build_train_args(e1, Path("d.yaml"), Path("runs"), "cpu")
