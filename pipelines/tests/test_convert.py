import json
from pathlib import Path

import yaml

from pipelines.bdd100k import convert

CLASSES = Path(__file__).resolve().parents[2] / "configs" / "classes.yaml"


def _make(root: Path, split: str, name: str, tod: str, weather: str):
    (root / "100k" / split).mkdir(parents=True, exist_ok=True)
    (root / "label" / split).mkdir(parents=True, exist_ok=True)
    (root / "100k" / split / f"{name}.jpg").write_bytes(b"x")
    label = {
        "name": name,
        "attributes": {"timeofday": tod, "weather": weather, "scene": "city street"},
        "frames": [{"objects": [
            {"category": "car", "box2d": {"x1": 100, "y1": 100, "x2": 300, "y2": 200}},
            {"category": "traffic light", "box2d": {"x1": 1, "y1": 1, "x2": 9, "y2": 9}},
            {"category": "rider", "box2d": {"x1": 5, "y1": 5, "x2": 5, "y2": 5}},
        ]}],
    }
    (root / "label" / split / f"{name}.json").write_text(json.dumps(label))


def test_to_yolo_filters_and_normalizes():
    objs = [
        {"category": "car", "box2d": {"x1": 0, "y1": 0, "x2": 1280, "y2": 720}},
        {"category": "traffic sign", "box2d": {"x1": 0, "y1": 0, "x2": 10, "y2": 10}},
    ]
    lines = convert.to_yolo(objs, {"car": 0})
    assert lines == ["0 0.500000 0.500000 1.000000 1.000000"]


def test_round_robin_favors_rare_groups():
    import random
    items = [{"timeofday": "day"} for _ in range(50)] + [{"timeofday": "night"} for _ in range(5)]
    got = convert.round_robin_sample(items, 10, ["timeofday"], random.Random(0))
    assert sum(i["timeofday"] == "night" for i in got) == 5


def test_end_to_end(tmp_path):
    for i in range(4):
        _make(tmp_path, "train", f"t{i}", "night" if i % 2 else "daytime", "rainy")
        _make(tmp_path, "val", f"v{i}", "daytime", "clear")
    cfg = {
        "seed": 1, "raw": {"images": str(tmp_path / "100k"), "labels": str(tmp_path / "label")},
        "output": str(tmp_path / "out"), "subset": {"train": 3, "val": 2, "test": 2},
        "stratify_by": ["timeofday", "weather"], "link_images": True,
    }
    out = convert.run(cfg, CLASSES)
    assert len(list((out / "labels" / "train").glob("*.txt"))) == 3
    lab = next((out / "labels" / "train").glob("*.txt")).read_text().strip().splitlines()
    assert len(lab) == 1 and lab[0].startswith("0 ")  # chỉ giữ car
    assert yaml.safe_load((out / "data.yaml").read_text())["names"][0] == "car"
    assert (out / "manifest.csv").exists()
