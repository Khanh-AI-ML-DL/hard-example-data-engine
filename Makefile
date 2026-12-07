SHELL := /bin/bash
-include .env
export

.PHONY: help setup link-data check-data convert test lint backend clean-pyc

help:
	@grep -E '^[a-z-]+:.*##' Makefile | awk -F':.*## ' '{printf "  %-12s %s\n", $$1, $$2}'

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
	.venv/bin/uvicorn backend.app.main:app --reload --port $${BACKEND_PORT:-8000}
