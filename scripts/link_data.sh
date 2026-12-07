#!/usr/bin/env bash
# Tạo symlink từ data/raw/ tới dữ liệu BDD100K nằm ngoài repo.
set -euo pipefail
cd "$(dirname "$0")/.."
[ -f .env ] && set -a && source .env && set +a
: "${DATA_ROOT:?Hãy đặt DATA_ROOT trong .env (xem .env.example)}"
[ -d "$DATA_ROOT/100k" ]  || { echo "Không thấy $DATA_ROOT/100k";  exit 1; }
[ -d "$DATA_ROOT/label" ] || { echo "Không thấy $DATA_ROOT/label"; exit 1; }
ln -sfn "$DATA_ROOT/100k"  data/raw/images
ln -sfn "$DATA_ROOT/label" data/raw/labels
echo "OK: data/raw/images -> $DATA_ROOT/100k"
echo "OK: data/raw/labels -> $DATA_ROOT/label"
