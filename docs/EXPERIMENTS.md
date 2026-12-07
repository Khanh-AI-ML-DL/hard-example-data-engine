# Nhật ký thực nghiệm

Công bằng: cùng seed, cùng số epoch, cùng tập val/test. Điểm cốt lõi cần chứng minh: **E3 > E2**.

| Mã | Cấu hình | mAP50 | mAP50-95 | Đêm | Mưa | Lớp hiếm | Tag Git |
|---|---|---|---|---|---|---|---|
| E0 | Baseline dữ liệu thật | | | | | | |
| E1 | + augmentation | | | | | | |
| E2 | + synthetic ngẫu nhiên | | | | | | |
| E3 | + synthetic theo failure profile | | | | | | |
| E4 | E3 + pre-label/verify | | | | | | |
| E5 | Vòng lặp khép kín | | | | | | |
