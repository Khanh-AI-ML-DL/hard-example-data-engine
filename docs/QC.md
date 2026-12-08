# QC tự động

Mục tiêu: mỗi con số và mỗi tập dữ liệu đưa vào báo cáo đều đã qua kiểm tra máy.
QC **không thay thế** việc nhìn ảnh bằng mắt, nó chỉ chặn các lỗi sai rõ ràng và lỗi quy trình.

Mức độ: **error** làm QC thất bại (thoát mã 1); **warning** chỉ cảnh báo (với `--strict` cũng thất bại).
Ngưỡng nằm trong `configs/qc.yaml`.

## 1. Quy tắc nhãn (`pipelines/qc/rules.py`)

Kiểm tra từng dòng nhãn YOLO. Dùng chung cho dữ liệu thật, synthetic và nhóm "Lỗi quy tắc" của Verify.

| Mã | Mức mặc định | Ý nghĩa |
|---|---|---|
| FORMAT | error | Dòng không đủ 5–6 số hoặc không phải số |
| CLASS_ID | error | id lớp ngoài `configs/classes.yaml` |
| RANGE | error | Tọa độ ngoài [0,1], rộng/cao ≤ 0, hộp vượt biên ảnh |
| TOO_SMALL | warning | Cạnh hộp < `min_box_px` pixel |
| ASPECT | warning | Tỉ lệ rộng/cao cực đoan |
| DUPLICATE | warning | Hai hộp cùng lớp có IoU ≥ `dup_iou` |
| TOO_MANY | warning | Quá nhiều hộp trong một ảnh |

## 2. QC dữ liệu (`make qc`, `make qc-synth`)

Quét toàn bộ `images/<split>`, `labels/<split>`, `manifest.csv`.

| Mã | Mức | Ý nghĩa |
|---|---|---|
| MISSING_LABEL | error | Ảnh không có tệp nhãn |
| IMAGE_CORRUPT | error | Ảnh không mở được hoặc hỏng |
| LEAKAGE_NAME | error | Cùng tên ảnh xuất hiện ở hai split |
| LEAKAGE_HASH | error | Cùng nội dung ảnh ở hai split (bật bằng `--hash`) |
| MANIFEST_MISSING / MANIFEST_NBOXES | error | Manifest thiếu ảnh hoặc `n_boxes` lệch số hộp thực |
| NO_IMAGES / NO_MANIFEST | error | Thiếu dữ liệu |
| ORPHAN_LABEL, DUP_IMAGE, IMAGE_SIZE, MANIFEST_EXTRA | warning | Nhãn mồ côi, ảnh trùng trong cùng split, kích thước ảnh khác 1280×720, manifest thừa |
| MANY_EMPTY | warning | Quá nhiều ảnh không có hộp |
| SLICE_TOO_SMALL | warning | Lát đánh giá có ít hơn `min_images` ảnh nên sẽ bị bỏ qua |

Kết quả: `results/qc/dataset_qc.json` (có số hộp theo lớp, ví dụ lỗi đầu tiên mỗi loại).

**Lô synthetic:** `make qc-synth ROOT=...` chạy chế độ `--strict --hash`. Nên đặt trong `configs/qc.yaml`
`labels.severity: {TOO_SMALL: error, DUPLICATE: error}` khi kiểm tra synthetic, vì nhãn mô phỏng không nên có lỗi dạng này.

## 3. QC thí nghiệm (`make qc-exp`)

| Mã | Mức | Ý nghĩa |
|---|---|---|
| UNFAIR_CONFIG | error | `seed/model/epochs/imgsz/batch` khác nhau giữa E0–E5; E1–E5 khác augmentation; E2 và E3 khác tỉ lệ synthetic |
| NO_ABLATION | warning | E0 và E1 không khác nhau về augmentation |
| METRIC_RANGE / METRIC_ORDER | error | mAP ngoài [0,1], NaN, hoặc mAP50 < mAP50-95 |
| NO_OVERALL | error | Kết quả thiếu lát `all` |
| UNKNOWN_CLASS, AP_WITHOUT_GT | error / warning | Lớp lạ; có AP mà không có hộp ground truth |
| TEST_BEFORE_VAL | error | Có kết quả test nhưng chưa có kết quả val (vi phạm kỷ luật chỉ chạy test sau khi chốt cấu hình) |
| REGRESSION | warning | Thí nghiệm sau thấp hơn thí nghiệm trước quá `regression_tol` ở một lát nào đó |
| ALL_ZERO | warning | mAP tổng bằng 0, thường do sai nhãn hoặc đường dẫn |
| PROFILE_SCHEMA / PROFILE_CLASS / PROFILE_GAP | error | Failure profile sai cấu trúc |

`REGRESSION` là bằng chứng cho giả thuyết H3: cải thiện lát yếu mà không làm tụt các lát khác.
Cảnh báo này không có nghĩa là sai, nhưng phải được giải thích trong báo cáo.

## 4. QC nhãn tự động so với gold set (`make qc-prelabel`)

```bash
make qc-prelabel PRED=data/prelabel/auto_accept/labels GOLD=data/gold/labels
```

Ghép hộp theo IoU (mặc định 0.5, cùng lớp), tính precision, recall, F1 tổng và theo lớp. Đạt khi F1 ≥ `autoaccept_min_f1` (mặc định 0.95, nên chỉnh theo mục tiêu của bạn).
Chỉ so các ảnh có mặt ở cả hai thư mục; số ảnh bị loại được báo cáo. Gold set phải **không** nằm trong dữ liệu huấn luyện của hai mô hình pre-label.

## 5. Khi nào chạy

| Thời điểm | Lệnh | Điều kiện đi tiếp |
|---|---|---|
| Sau `make convert` | `make qc` | Không có error |
| Trước khi đóng gói lên Colab | `make qc` | Không có error, đã đọc cảnh báo SLICE_TOO_SMALL |
| Nhận lô synthetic về | `make qc-synth ROOT=...` | Không có error, đã xem mẫu bằng mắt |
| Sau mỗi thí nghiệm | `make qc-exp` | Không có error; mọi REGRESSION đã có giải thích |
| Trước khi nộp báo cáo | `make qc-all` và `make qc-prelabel` | Tất cả đạt |

CI trên GitHub chạy `experiment_qc` cho mỗi PR, nên cấu hình thí nghiệm không công bằng sẽ bị chặn trước khi gộp.
Dữ liệu thật không có trong CI, vì vậy `make qc` phải chạy trên máy của bạn.
Hãy commit các tệp trong `results/qc/` để làm bằng chứng cho báo cáo.

## 6. Mở rộng

- Thêm quy tắc mới: viết vào `check_label_lines` và thêm mã vào `DEFAULT_SEVERITY`, rồi viết test trong `pipelines/tests/test_qc.py`.
- Verify engine nên gọi `check_label_lines` để xác định nhóm "Lỗi quy tắc", để một nguồn quy tắc duy nhất.
- Với synthetic, có thể thêm kiểm tra tỉ lệ che khuất khi script CARLA ghi kèm thông tin này vào tệp metadata.
