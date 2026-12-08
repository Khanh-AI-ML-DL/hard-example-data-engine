#!/usr/bin/env bash
# Nén data/processed/bdd_subset thành zip (zip theo symlink => chứa ảnh thật).
set -euo pipefail
cd "$(dirname "$0")/../data/processed"
[ -d bdd_subset ] || { echo "Chưa có bdd_subset. Chạy make convert trước."; exit 1; }
rm -f bdd_subset.zip
zip -qr bdd_subset.zip bdd_subset
ls -lh bdd_subset.zip
echo "Tải bdd_subset.zip lên Google Drive (MyDrive/hard-example/)."
