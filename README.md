# Hard Example Data Engine

Đồ án tốt nghiệp: hệ thống **data engine cho mẫu khó** trong phát hiện đối tượng giao thông.
Vòng lặp: huấn luyện → đánh giá theo lát cắt → failure profile → tạo mẫu khó
(AI synthetic + khai thác dữ liệu thật) → pre-label + verify trên CVAT → huấn luyện lại.

| Sơ đồ | Tệp |
|---|---|
| Vòng lặp khép kín | `docs/diagrams/02_closed_loop.png` |
| AI synthetic | `docs/diagrams/01_ai_synthetic_flow.png` |
| Pre-label + Verify | `docs/diagrams/04_prelabel_verify.png` |
| Cổng web cục bộ | `docs/diagrams/03_local_portal.png` |
| Mockup giao diện | `docs/diagrams/05_ui_mockup.png` |

## Phân vai theo máy

| Nơi chạy | Việc |
|---|---|
| MacBook M4 | Cổng web, backend, CVAT, xử lý dữ liệu, Verify, dashboard, fine-tune thử |
| GPU cloud (Linux, NVIDIA) | CARLA sinh ảnh synthetic theo lô |
| Google Colab | Huấn luyện chính E0–E5 |

Hướng dẫn đầy đủ từng giai đoạn: **[docs/GUIDELINE.md](docs/GUIDELINE.md)**.

QC tự động (dữ liệu, thí nghiệm, nhãn tự động): **[docs/QC.md](docs/QC.md)**, chạy `make qc-all`.

## Cấu trúc repo

```
backend/      FastAPI + SQLite (API cho cổng web)
frontend/     Giao diện web theo mockup
pipelines/    Mã xử lý: bdd100k, synthetic, prelabel, verify, train, eval
configs/      classes, dataset, experiments (E0-E5), scenarios, failure_profiles
scripts/      Script tiện ích
notebooks/    Notebook Colab
docs/         Sơ đồ, báo cáo
data/         KHÔNG commit (raw/processed/synthetic); gold/ được commit
runs/         Kết quả huấn luyện (không commit)
results/      JSON cắt lát mAP (commit)
```

## Bắt đầu

```bash
cp .env.example .env        # kiểm tra lại DATA_ROOT
make setup                  # venv Python 3.12 + thư viện + pre-commit
make link-data              # data/raw/images, data/raw/labels -> DATA_ROOT
make check-data             # đếm ảnh/JSON, phân bố ngày-đêm-thời tiết
make convert                # tập con YOLO + manifest.csv + data.yaml
make test
make setup-train && make smoke   # chạy thử E0 nhỏ
make backend                # http://localhost:8000/health
```

Dữ liệu BDD100K nằm ngoài repo. Ảnh trong `data/processed` là symlink (tiết kiệm ổ).
Để đẩy lên Colab, đặt `link_images: false` trong `configs/dataset.yaml` rồi nén thư mục kết quả.

## Quy ước làm việc

- Nhánh: `main` luôn chạy được; làm việc trên `feat/<tên>`, `fix/<tên>`, `exp/<mã>`; gộp qua PR.
- Commit theo Conventional Commits: `feat:`, `fix:`, `docs:`, `refactor:`, `test:`, `chore:`, `exp:`.
- Mỗi thí nghiệm có một tệp trong `configs/experiments/`. Chạy xong thì gắn tag, ví dụ `exp-E0`,
  và ghi mAP vào `docs/EXPERIMENTS.md`.
- Cố định `seed: 42` và ghi lại cấu hình để tái lập kết quả.
- Không commit ảnh, trọng số (`*.pt`), zip, `.env`. Hook `check-added-large-files` sẽ chặn tệp quá 1 MB.
