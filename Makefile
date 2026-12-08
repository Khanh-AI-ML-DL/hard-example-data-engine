SHELL := /bin/bash
PORT ?= 8000
EXP ?= E0
WEIGHTS ?= runs/$(EXP)/weights/best.pt

.PHONY: qc qc-synth qc-exp qc-prelabel qc-all help setup setup-train link-data check-data convert smoke train eval profile pack test lint backend

help:
	@grep -E "^[a-z-]+:.*##" Makefile | awk -F":.*## " "{printf \"  %-12s %s\\n\", \$$1, \$$2}"

setup: ## Tạo venv Python 3.12 và cài thư viện
	python3.12 -m venv .venv
	.venv/bin/pip install -U pip
	.venv/bin/pip install -e ".[backend,dev]"
	.venv/bin/pre-commit install

link-data: ## Tạo symlink data/raw/* -> DATA_ROOT
	bash scripts/link_data.sh

check-data: ## Kiểm tra cấu trúc và số lượng dữ liệu BDD100K
	.venv/bin/python -m pipelines.bdd100k.check_data

convert: ## Lọc tập con + chuyển BDD100K -> YOLO (xem configs/dataset.yaml)
	.venv/bin/python -m pipelines.bdd100k.convert

test: ## Chạy test
	.venv/bin/pytest

lint: ## Kiểm tra style
	.venv/bin/ruff check .

backend: ## Chạy backend FastAPI (localhost)
	.venv/bin/uvicorn backend.app.main:app --reload --port $(PORT)

setup-train: ## Cài ultralytics (torch) cho huấn luyện
	.venv/bin/pip install -e ".[train]"

smoke: ## Chạy thử E0 rất nhỏ (1 epoch, 2% ảnh) để kiểm tra pipeline
	.venv/bin/python -m pipelines.train.train_yolo --exp E0 --epochs 1 --fraction 0.02 --batch 8

train: ## Huấn luyện: make train EXP=E0
	.venv/bin/python -m pipelines.train.train_yolo --exp $(EXP)

eval: ## Cắt lát mAP: make eval EXP=E0 [WEIGHTS=...]
	.venv/bin/python -m pipelines.eval.slice_eval --exp $(EXP) --weights $(WEIGHTS)

profile: ## Sinh failure profile từ kết quả cắt lát: make profile EXP=E0
	.venv/bin/python -m pipelines.eval.failure_profile --result results/$(EXP)_slices_val.json

pack: ## Nén tập con (theo symlink) để đưa lên Colab/Drive
	bash scripts/pack_for_colab.sh

qc: ## QC dữ liệu thật: make qc [ROOT=data/processed/bdd_subset]
	.venv/bin/python -m pipelines.qc.dataset_qc --root $(or $(ROOT),data/processed/bdd_subset)

qc-synth: ## QC lô synthetic (nghiêm ngặt): make qc-synth ROOT=data/synthetic/batch01
	.venv/bin/python -m pipelines.qc.dataset_qc --root $(ROOT) --no-manifest --strict --hash --out results/qc/synthetic_qc.json

qc-exp: ## QC thí nghiệm (công bằng, số liệu, tụt lát)
	.venv/bin/python -m pipelines.qc.experiment_qc

qc-prelabel: ## Độ chính xác nhãn tự động vs gold: make qc-prelabel PRED=... GOLD=data/gold/labels
	.venv/bin/python -m pipelines.qc.prelabel_qc --pred $(PRED) --gold $(or $(GOLD),data/gold/labels)

qc-all: qc qc-exp ## Chạy QC dữ liệu + thí nghiệm
