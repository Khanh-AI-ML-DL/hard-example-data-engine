# GUIDELINE – Hard Example Data Engine

Tài liệu hướng dẫn thực hiện đồ án từ đầu đến cuối. Mỗi giai đoạn có: **mục tiêu → các bước → tiêu chí xong (DoD) → lỗi thường gặp**.
Các mốc thời gian là ước lượng, hãy điều chỉnh theo hạn nộp của bạn.

---

## 0. Ý tưởng cốt lõi

Mô hình phát hiện đối tượng thường yếu ở **ca khó** (đêm, mưa, sương, xe máy bị che khuất, lớp hiếm). Hệ thống làm việc sau:

1. Huấn luyện baseline, **đo mAP theo lát cắt** để tìm điểm yếu → **failure profile**.
2. **Tạo mẫu khó** đúng điểm yếu đó (synthetic bằng CARLA + khai thác ảnh thật).
3. **Pre-label + Verify** để gán nhãn nhanh, người chỉ sửa những ảnh cần rà soát trên CVAT.
4. Huấn luyện lại với dataset mẫu khó (+ replay buffer), lặp 2–3 vòng.

**Đóng góp cần chứng minh bằng số liệu:**

| Giả thuyết | So sánh | Ý nghĩa |
|---|---|---|
| H1 | E3 > E2 | Sinh dữ liệu **có định hướng** tốt hơn sinh ngẫu nhiên |
| H2 | Verify tiết kiệm công | Tỉ lệ tự chấp nhận cao mà nhãn vẫn đúng so với gold set |
| H3 | E5 > E4 > E3 | Vòng lặp khép kín cải thiện dần trên lát yếu mà không làm tụt lát khác |

Nếu H1 không đúng, vẫn là kết quả hợp lệ: hãy phân tích nguyên nhân (sim-to-real, số lượng, chất lượng nhãn).

---

## 1. Phân vai máy và dữ liệu

| Nơi chạy | Việc | Không làm |
|---|---|---|
| MacBook M4 (16 GB, ~39 GB trống) | Cổng web, backend, CVAT, chuyển dữ liệu, Verify, dashboard, chạy thử train nhỏ | CARLA (cần GPU NVIDIA), train dài |
| Google Colab (GPU) | Train và đánh giá E0–E5 | Lưu dữ liệu lâu dài (dùng Drive) |
| GPU cloud Linux | Chạy CARLA sinh ảnh theo lô, tải kết quả về rồi **tắt máy** | Chạy cổng web |

Dữ liệu **không nằm trong Git**. Trong Git chỉ có: mã, cấu hình, failure profile, kết quả JSON nhỏ, danh sách gold set, tài liệu.

---

## 2. Cập nhật repo với mã mới

Bạn đã tạo repo từ bản đầu. Bản mới thêm: train/eval/failure profile, notebook Colab, các lệnh `make`.

```bash
cd ~/projects
unzip -o ~/Downloads/hard-example-data-engine.zip      # ghi đè lên thư mục repo
cd hard-example-data-engine
git status                                             # xem các tệp mới/đổi
git checkout -b feat/e0-baseline
git add . && git commit -m "feat: thêm train, slice eval, failure profile, notebook Colab"
```

`.env`, `.venv/`, `data/` bị `.gitignore` nên không bị ảnh hưởng.

---

## 3. Giai đoạn 1 – Dữ liệu thật (1–3 ngày)

**Mục tiêu:** có tập con YOLO + `manifest.csv` + `data.yaml`, cố định bằng seed.

```bash
cp .env.example .env     # sửa DATA_ROOT nếu cần
make setup
make link-data
make check-data
```

Cần đọc kết quả `check-data`:
- Mỗi split phải có `khớp` ≈ số ảnh (ảnh và JSON cùng tên). Nếu `test` có ảnh mà không có nhãn thì bình thường, vì test gốc của BDD100K không công khai nhãn; repo không dùng test gốc.
- Phân bố `timeofday`, `weather` cho biết đêm/mưa/sương/tuyết có bao nhiêu ảnh. **Lát nào dưới ~30 ảnh trong val sẽ bị bỏ qua khi cắt lát**, nên xem có cần tăng `subset.val` hay không.

Chọn kích thước tập con trong `configs/dataset.yaml`:

| Mục đích | train | val | test |
|---|---|---|---|
| Chạy thử trên Mac | 500 | 200 | 200 |
| Thực nghiệm chính (khuyến nghị) | 10000 | 1000 | 1000 |
| Nếu lát hiếm quá ít ảnh | 10000 | 2000 | 1000 |

```bash
make convert
```

Kiểm tra thủ công (bắt buộc, 15 phút):
- Mở 5–10 ảnh trong `data/processed/bdd_subset/images/train` cùng tệp `labels/train/*.txt` tương ứng, vẽ thử hộp lên ảnh để chắc chắn tọa độ đúng.
- `manifest.csv`: đếm theo `timeofday`/`weather`, xác nhận lát hiếm đã được lấy nhiều hơn tự nhiên.
- Ghi lại số liệu (số ảnh, số hộp mỗi lớp) vào `docs/report/dataset_stats.md` cho chương thực nghiệm.

Chạy QC dữ liệu: `make qc` (xem `docs/QC.md`). Phải không có **error** trước khi đóng gói lên Colab; đọc kỹ cảnh báo `SLICE_TOO_SMALL`.

**DoD:** `make test` xanh; `make qc` không có error; có `data.yaml`; thống kê dataset đã ghi.

**Lỗi thường gặp**
- *Mất ảnh khi dọn ổ:* ảnh trong `data/processed` là symlink tới `data/raw` → `DATA_ROOT`. Đừng xóa `100k/` khi còn dùng. Dùng `link_images: false` nếu muốn bản sao độc lập.
- *Đường dẫn có dấu/dấu cách:* luôn đặt trong ngoặc kép trong `.env`.

---

## 4. Giai đoạn 2 – Gold set (3–5 ngày, làm song song)

**Mục tiêu:** 200–500 ảnh do **bạn tự duyệt kỹ** trong CVAT, dùng làm chuẩn cho Verify.

Nguyên tắc để số liệu không bị "ảo":
- Gold set lấy từ ảnh train gốc **chưa nằm trong tập con** và **không dùng để huấn luyện**, để đo độ chính xác nhãn tự chấp nhận mà không rò rỉ.
- Cân đối theo ngày/đêm/thời tiết giống tập con (cả ca khó).
- Viết **quy tắc gán nhãn** (1 trang): lớp nào là `rider` so với `person`, xe máy bị che bao nhiêu thì vẫn gán, hộp nhỏ dưới bao nhiêu pixel thì bỏ. Dùng đúng một quy tắc cho gold set, synthetic và verify.

Các bước:
1. Chạy CVAT bằng Docker (docs của CVAT hướng dẫn `docker compose`). Kiểm tra sớm xem trên chip Apple có chậm do giả lập amd64 không; nếu chậm thì chạy CVAT trên máy cloud nhỏ.
2. Tạo project với 7 lớp trong `configs/classes.yaml`.
3. Tạo task, nhập nhãn gốc BDD (đã chuyển sang YOLO/COCO) để **sửa** thay vì vẽ lại từ đầu.
4. Xuất định dạng YOLO về `data/gold/` (chỉ commit danh sách tên ảnh và nhãn txt, không commit ảnh).

**DoD:** `data/gold/` có danh sách và nhãn; có tài liệu quy tắc gán nhãn.

---

## 5. Giai đoạn 3 – E0 baseline và failure profile (1–2 tuần)

**Mục tiêu:** baseline có thể tái lập + danh sách điểm yếu có số liệu.

### 5.1 Chạy thử trên Mac (kiểm tra pipeline, ~5 phút)

```bash
make setup-train
make smoke        # 1 epoch, 2% ảnh, thiết bị tự chọn (mps/cpu)
```

Nếu lỗi MPS, thêm `--device cpu` vào lệnh `python -m pipelines.train.train_yolo ...`. Mục đích chỉ là xác nhận chạy được từ đầu đến cuối.

### 5.2 Huấn luyện thật trên Colab

1. `make pack` rồi tải `data/processed/bdd_subset.zip` lên `MyDrive/hard-example/`.
2. Mở `notebooks/E0_baseline_colab.ipynb` bằng Colab, sửa `REPO_URL`, chọn Runtime GPU, chạy lần lượt.
3. Kết quả lưu thẳng lên Drive (`runs/`, `results/`). Nếu Colab ngắt, thêm `--resume` và chạy lại.

Quy ước thiết kế thí nghiệm (không đổi giữa các E):
- Cùng `seed: 42`, cùng tập val/test, cùng `epochs`, `imgsz`, mô hình.
- **E0 tắt augmentation** (`hyp` trong `configs/experiments/E0.yaml`), **E1 bật mặc định**; E2–E5 giữ như E1 để mỗi bước chỉ thay đổi một yếu tố.
- Chọn cấu hình bằng **val**; **test chỉ chạy một lần** khi đã chốt, để tránh "học vẹt" trên test.
- Nếu tài nguyên cho phép, chạy E0 và E3 với **3 seed** để báo cáo trung bình ± độ lệch.

### 5.3 Đọc kết quả cắt lát

```bash
# Colab đã chạy slice_eval; trên Mac bạn có thể chạy lại bằng:
make eval EXP=E0
make profile EXP=E0
```

- `results/E0_slices_val.json`: mAP50, mAP50-95, AP theo lớp cho từng lát.
- `configs/failure_profiles/E0.json`: top điểm yếu, mỗi mục gồm `conditions` (vd `{timeofday: night, weather: rainy}`), `class`, `ap`, `reference_ap`, `gap`, `n_images`.
- Lát có `skipped`/`insufficient_slices` nghĩa là không đủ ảnh để kết luận, đừng diễn giải như "mô hình tốt".

Cách diễn giải: `gap` của một lát là mức AP thấp hơn tham chiếu (mAP tổng hoặc AP của lớp đó trên toàn val). Một lớp yếu ở khắp nơi (vd `bike`) chỉ ra lớp hiếm; một lớp yếu chỉ ở lát đêm chỉ ra vấn đề điều kiện chiếu sáng. Hai kiểu này cần kiểu dữ liệu bù khác nhau.

Sau khi tải kết quả về Mac:

```bash
git checkout -b exp/E0
git add results/E0_*.json configs/failure_profiles/E0.json docs/EXPERIMENTS.md
git commit -m "exp: E0 baseline và failure profile"
git tag exp-E0
```

Điền bảng vào `docs/EXPERIMENTS.md`.

Chạy `make qc-exp` để kiểm tra công bằng giữa các thí nghiệm và tính hợp lý của số liệu.

**DoD:** có `best.pt` (trên Drive), JSON cắt lát, failure profile, bảng E0 đã điền, `make qc-exp` không có error, tag `exp-E0`.

**Lỗi thường gặp**
- *mAP rất thấp (<0.05) ở mọi lát:* kiểm tra nhãn (vẽ hộp lên ảnh), thứ tự lớp trong `classes.yaml`, và đường dẫn `path` trong `data.yaml` đã được ghi đè bằng `--data-root`.
- *Hết bộ nhớ GPU:* giảm `--batch` (32 → 16 → 8).
- *Colab chậm khi đọc ảnh từ Drive:* luôn giải nén zip vào `/content` (đĩa cục bộ) trước khi train.
- *Vật nhỏ bị bỏ sót:* ảnh BDD là 1280×720, `imgsz: 640` làm vật nhỏ mất chi tiết. Có thể thử 960 cho **tất cả** E để vẫn công bằng.

---

## 6. Giai đoạn 4 – E1 augmentation (vài ngày)

Chạy `make train EXP=E1` (hoặc notebook với `--exp E1`), đánh giá cắt lát như E0. Đây là mốc "làm tốt bằng kỹ thuật thông thường", để E2/E3 chứng minh synthetic có giá trị thêm.

---

## 7. Giai đoạn 5 – AI synthetic (2–3 tuần, phụ thuộc cloud)

**Quy trình:** failure profile → form tạo kịch bản JSON → CARLA (cloud) → kiểm tra + chuyển nhãn → COCO/YOLO/VOC/CVAT XML → nạp về Mac.

1. **Kịch bản JSON** (mẫu `configs/scenarios/example.json`): map, giờ, góc mặt trời, mưa, sương, vật thể và số lượng, mô tả ca khó, định dạng xuất, số ảnh, seed. Mỗi mục trong failure profile sinh một hoặc nhiều kịch bản (vd đêm + mưa + `motor`/`rider` → tăng số xe máy, mưa 0.5–0.9, nhiều phương án góc mặt trời).
2. **Script CARLA** (`pipelines/synthetic/`): đọc JSON, đặt thời tiết, spawn xe và người, thu ảnh RGB, LiDAR và nhãn gốc (instance segmentation hoặc bbox 3D chiếu xuống 2D). Cố định seed để tái lập.
3. **Kiểm tra + chuyển nhãn:** loại hộp bị che khuất quá ngưỡng, hộp nhỏ hơn ngưỡng pixel, hộp ngoài khung; chuyển nhãn sang cùng 7 lớp và cùng quy tắc với dữ liệu thật.
4. **Nạp về Mac**, nhìn mẫu ngẫu nhiên 50–100 ảnh trước khi dùng. Gửi một phần sang CVAT để kiểm tra.

Thuê GPU cloud: chọn Linux có GPU NVIDIA, thử một lô 20 ảnh trước, đo thời gian mỗi ảnh để ước chi phí, sinh xong thì tải về và **tắt máy**.

**Phương án dự phòng (chuẩn bị sớm):** nếu không thuê được GPU hoặc CARLA khó cài, sinh mẫu khó bằng biến đổi ảnh thật (thêm mưa/sương/giảm sáng, hoặc mô hình khuếch tán có điều kiện). Ghi rõ trong báo cáo đây là phương án nào.

**Thiết kế E2 vs E3 để so sánh công bằng:**
- Cùng **số lượng** ảnh synthetic và cùng tỉ lệ trộn (thử 10%, 20%, 30%).
- E2: kịch bản lấy mẫu ngẫu nhiên trong toàn không gian tham số. E3: kịch bản bám failure profile.
- Cùng bộ lọc chất lượng, cùng seed huấn luyện.

**Sim-to-real:** synthetic có phân bố khác ảnh thật. Báo cáo cả mAP tổng (để chắc chắn không giảm) lẫn mAP trên lát yếu. Nếu tỉ lệ cao làm tụt mAP tổng, hãy trình bày đó là kết quả và chọn tỉ lệ vừa phải.

Mỗi lô synthetic phải qua `make qc-synth ROOT=data/synthetic/<lô>` trước khi trộn vào huấn luyện.

**DoD:** có ít nhất một lô synthetic đã qua QC, xuất được YOLO/COCO, nạp được vào CVAT; E2 và E3 đã chạy.

---

## 8. Giai đoạn 6 – Pre-label + Verify (1–2 tuần)

Theo sơ đồ: 2 mô hình pre-label (ví dụ YOLOv8n và YOLOv8s, hoặc hai họ khác nhau) → verify engine → 3 nhóm → CVAT → quay lại verify.

Phân nhóm cho từng ảnh (đặt ngưỡng trong cấu hình, tinh chỉnh bằng gold set):
- **Tự chấp nhận:** mọi hộp có độ tin cậy cao và hai mô hình đồng thuận (IoU ≥ ngưỡng, cùng lớp). Vẫn **lấy mẫu 5–10%** để kiểm tra.
- **Cần rà soát:** tin cậy thấp hoặc hai mô hình bất đồng.
- **Lỗi quy tắc:** hộp ngoài ảnh, kích thước phi lý, trùng lặp (NMS/IoU cao cùng lớp), vi phạm quy tắc gán nhãn.

Các số cần đo và báo cáo (đây chính là bằng chứng cho H2):

| Chỉ số | Cách đo |
|---|---|
| Tỉ lệ tự chấp nhận | số ảnh tự chấp nhận / tổng |
| Độ chính xác nhãn tự chấp nhận | so với gold set (precision/recall/F1 ở IoU 0.5, hoặc mAP của nhãn so với nhãn chuẩn) |
| Thời gian tiết kiệm | thời gian sửa tay khi có pre-label so với vẽ từ đầu trên cùng 50 ảnh (bấm giờ) |
| Số lượt sửa | số hộp thêm/xóa/chỉnh mỗi ảnh |

Lưu ý: nếu pre-label dùng mô hình được huấn luyện trên chính ảnh đang gán nhãn thì độ tin cậy sẽ cao giả tạo. Dùng ảnh **chưa thấy** khi pre-label.

Độ chính xác nhãn tự chấp nhận đo bằng `make qc-prelabel PRED=... GOLD=data/gold/labels`; dùng `pipelines/qc/rules.py` để xác định nhóm "Lỗi quy tắc".

**DoD:** pipeline chạy trên ≥ 1000 ảnh, có bảng chỉ số trên, có biểu đồ phân bố ba nhóm.

---

## 9. Giai đoạn 7 – Cổng web cục bộ (làm song song, 2–3 tuần)

Kiến trúc: **FastAPI + SQLite**, kho ảnh và nhãn trên đĩa, frontend theo `docs/diagrams/05_ui_mockup.png`, chạy `localhost`, một người dùng.

Thứ tự gợi ý (mỗi bước xong là chạy được):
1. Backend: `/health` (đã có), lưu và đọc cấu hình kịch bản, danh sách dataset (SQLite).
2. Trang **AI synthetic**: form tham số → ghi file kịch bản JSON → hiển thị nơi nạp kết quả từ cloud.
3. Trang **Pre-label & Verify**: danh sách ảnh theo 3 nhóm, nút gửi sang CVAT.
4. Tích hợp CVAT qua API: tạo task, nhập/xuất nhãn (đọc docs API của phiên bản CVAT bạn cài).
5. Trang **Xuất dữ liệu** (COCO/YOLO/VOC/CVAT XML) và **Dashboard** đọc JSON/CSV kết quả từ Colab.
6. **Gán nhãn 3D để làm sau cùng:** nếu thiếu thời gian, dùng khả năng 3D sẵn có của CVAT và ghi vào mục hướng phát triển.

Không làm giao diện hoàn hảo trước khi pipeline chạy; ưu tiên một **demo chạy được xuyên suốt**.

---

## 10. Giai đoạn 8 – Vòng lặp khép kín E4/E5 (1–2 tuần)

Mỗi vòng:
```
train → slice eval → failure profile mới → tạo mẫu khó (sim + khai thác thật) → verify → dataset mẫu khó
        → (+ replay buffer dữ liệu cũ) → train lại
```
- **Replay buffer:** trộn một phần dữ liệu cũ để tránh quên lát đã tốt. Báo cáo mAP **mọi lát** sau mỗi vòng, không chỉ lát yếu.
- **E4:** E3 cộng pre-label/verify cho ảnh thật khó. **E5:** lặp 2–3 vòng.
- Vẽ biểu đồ mAP theo vòng và theo lát.
- Dừng khi lát yếu không cải thiện thêm hoặc lát khác bắt đầu tụt.

---

## 11. Báo cáo và demo (bắt đầu viết từ tuần 1)

Cấu trúc chương gợi ý: Tổng quan → Cơ sở lý thuyết (phát hiện đối tượng, mAP, active learning/data engine, mô phỏng, sim-to-real) → Thiết kế hệ thống (5 sơ đồ trong `docs/diagrams/`) → Triển khai → Thực nghiệm E0–E5 → Đánh giá và thảo luận → Hạn chế → Hướng phát triển.

Phải nêu rõ: hạn chế phần cứng (không có GPU NVIDIA) và cách phân vai Mac/cloud/Colab; khoảng cách sim-to-real; kích thước tập con và việc lấy mẫu luân phiên; quy ước chỉ chạy test một lần.

Kịch bản demo (5–7 phút): tạo kịch bản → xem ảnh synthetic → gửi CVAT → Verify chia ba nhóm → xuất dataset → dashboard so sánh E0–E5. **Quay video dự phòng** và chuẩn bị dữ liệu mẫu nhỏ chạy offline.

Mỗi tuần viết 1 phần nhỏ ngay sau khi làm xong (kết quả còn mới), tránh dồn cuối kỳ.

---

## 12. Quy trình Git

- `main`: luôn chạy được, CI xanh. Mọi việc trên nhánh `feat/…`, `fix/…`, `exp/…`, `docs/…` rồi gộp bằng PR (tự review cũng được).
- Commit theo Conventional Commits: `feat:`, `fix:`, `docs:`, `refactor:`, `test:`, `chore:`, `exp:`.
- Mỗi thí nghiệm xong: commit cấu hình + JSON kết quả + failure profile, gắn tag `exp-E0`, `exp-E1`…
- **Không commit** ảnh, `*.pt`, `*.zip`, `.env`, `runs/`. Trọng số và dữ liệu lớn để trên Drive; ghi đường dẫn và checksum trong `docs/EXPERIMENTS.md`.
- Mỗi lần commit kết quả ghi kèm `git_commit` (đã nằm trong `runs/<EXP>/meta.json`) để truy ngược mã.
- Nên bật GitHub Issues/Project với các mốc ở mục 14.

---

## 13. Quản lý ổ đĩa (còn ~39 GB)

- Giữ `100k/` đã giải nén; chuyển `bdd100k_images_100k.zip` (5.3 GB) sang ổ ngoài hoặc xóa khi chắc chắn đủ ảnh.
- Xóa `bdd100k_det_20_labels/` và zip cùng tên (chỉ chứa ảnh, không có nhãn).
- Ảnh synthetic và checkpoint để trên Drive hoặc ổ ngoài, chỉ kéo về Mac phần cần xem.
- CVAT Docker tốn dung lượng: thỉnh thoảng `docker system df` và dọn image/volume không dùng.

---

## 14. Lộ trình và mốc kiểm tra

| Mốc | Nội dung | Kiểm tra xong |
|---|---|---|
| M1 | Dữ liệu + repo | `make check-data`, `make convert`, `make test` ổn; thống kê dataset |
| M2 | E0 + failure profile | Tag `exp-E0`; bảng cắt lát; danh sách điểm yếu |
| M3 | E1 + bộ kịch bản + CARLA chạy thử | Tag `exp-E1`; lô synthetic 20 ảnh hợp lệ |
| M4 | Synthetic đầy đủ + E2/E3 | So sánh E3 vs E2 có số liệu |
| M5 | Pre-label/Verify + gold set | Bảng chỉ số H2 |
| M6 | Cổng web + dashboard | Demo xuyên suốt chạy được |
| M7 | E4/E5 | Biểu đồ theo vòng và theo lát |
| M8 | Báo cáo + demo | Bản nháp đầy đủ, video dự phòng |

Nếu bị trễ, **cắt theo thứ tự**: gán nhãn 3D → số vòng lặp E5 (2 vòng thay vì 3) → độ hoàn thiện giao diện. Giữ nguyên: E0–E3, Verify với gold set, và demo.

---

## 15. Bảng rủi ro

| Rủi ro | Dấu hiệu | Cách xử lý |
|---|---|---|
| Không thuê được GPU/CARLA lỗi | Sau 1 tuần chưa sinh được ảnh | Chuyển phương án dự phòng (biến đổi ảnh/khuếch tán) |
| Sim-to-real làm tụt mAP | mAP tổng giảm khi tăng synthetic | Giảm tỉ lệ, trộn ảnh thật, báo cáo phân tích |
| Lát hiếm quá ít ảnh | `insufficient_slices` nhiều | Tăng `subset.val`, gộp lát |
| Colab bị ngắt/hết quota | Train dở | Checkpoint lên Drive, `--resume`, chia nhỏ epoch |
| Rò rỉ dữ liệu | mAP cao bất thường | Gold/val/test tách rời train, chỉ chạy test một lần |
| CVAT chạy chậm trên Apple | Giao diện giật, task lâu | Chạy CVAT trên máy cloud nhỏ |
| Hết ổ đĩa | Lỗi ghi | Mục 13 |

---

## 16. Checklist trước khi nộp

- [ ] Repo: README, hướng dẫn chạy, `make test` xanh, `make qc-all` không có error, tag các thí nghiệm
- [ ] `results/qc/*.json` đã commit làm bằng chứng QC
- [ ] Bảng E0–E5 đầy đủ, cùng seed và cấu hình, test chạy một lần
- [ ] Failure profile và kịch bản synthetic có trong repo
- [ ] Số liệu Verify (tỉ lệ tự chấp nhận, độ chính xác theo gold set, thời gian tiết kiệm)
- [ ] Biểu đồ mAP theo lát và theo vòng
- [ ] Phân tích sim-to-real và hạn chế
- [ ] Demo chạy được offline + video dự phòng
- [ ] Báo cáo trích dẫn BDD100K, CARLA, CVAT, YOLO/Ultralytics đúng giấy phép
