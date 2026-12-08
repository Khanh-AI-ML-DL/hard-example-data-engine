"""Huấn luyện YOLO theo tệp thí nghiệm configs/experiments/<EXP>.yaml.

Ví dụ:
  python -m pipelines.train.train_yolo --exp E0
  python -m pipelines.train.train_yolo --exp E0 --epochs 1 --fraction 0.02   # chạy thử
  python -m pipelines.train.train_yolo --exp E0 --data-root /content/bdd_subset  # Colab
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from pipelines.common import git_commit, load_yaml, pick_device, write_data_yaml


def build_train_args(exp: dict, data_yaml: Path, project: Path, device: str,
                     epochs: int | None = None, fraction: float | None = None,
                     batch: int | None = None) -> dict:
    args = {
        "data": str(data_yaml),
        "epochs": epochs or exp["epochs"],
        "imgsz": exp["imgsz"],
        "batch": batch or exp.get("batch", 16),
        "seed": exp["seed"],
        "deterministic": True,
        "project": str(project),
        "name": exp["id"],
        "exist_ok": True,
        "device": device,
        "plots": True,
    }
    if fraction:
        args["fraction"] = fraction
    args.update(exp.get("hyp") or {})  # E0 tắt augmentation, E1+ để mặc định
    return args


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True, help="E0..E5")
    ap.add_argument("--data-root", default=None, help="Thư mục bdd_subset thực tế (Colab)")
    ap.add_argument("--project", default="runs")
    ap.add_argument("--device", default=None)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--fraction", type=float, default=None)
    ap.add_argument("--batch", type=int, default=None)
    ap.add_argument("--resume", action="store_true", help="Tiếp tục từ last.pt (Colab bị ngắt)")
    a = ap.parse_args(argv)

    exp = load_yaml(f"configs/experiments/{a.exp}.yaml")
    d = exp["data"]
    if d.get("synthetic"):
        raise SystemExit("Trộn synthetic sẽ được thêm ở bước E2/E3.")

    project = Path(a.project).absolute()
    data_yaml = write_data_yaml(d["real"], project / a.exp / "data.yaml", a.data_root)
    device = a.device or pick_device()
    args = build_train_args(exp, data_yaml, project, device, a.epochs, a.fraction, a.batch)

    from ultralytics import YOLO  # import muộn để test không cần ultralytics

    if a.resume:
        model = YOLO(str(project / a.exp / "weights" / "last.pt"))
        model.train(resume=True)
    else:
        model = YOLO(exp["model"])
        model.train(**args)
    save_dir = Path(model.trainer.save_dir)
    (save_dir / "meta.json").write_text(json.dumps(
        {"experiment": exp, "train_args": args, "git_commit": git_commit()},
        indent=2, ensure_ascii=False))
    print(f"Xong. Trọng số: {save_dir / 'weights' / 'best.pt'}")


if __name__ == "__main__":
    main()
