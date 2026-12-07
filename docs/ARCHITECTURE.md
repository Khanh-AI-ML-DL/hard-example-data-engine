# Kiến trúc

Xem các sơ đồ trong `docs/diagrams/`. Luồng dữ liệu chính:

1. `pipelines/bdd100k`: BDD100K → YOLO/COCO, giữ `weather`, `timeofday`, `scene` để cắt lát.
2. `pipelines/train`, `pipelines/eval`: huấn luyện và mAP theo lát cắt → failure profile JSON.
3. `pipelines/synthetic`: kịch bản JSON → CARLA (cloud) → kiểm tra + chuyển nhãn → xuất COCO/YOLO/VOC/CVAT XML.
4. `pipelines/prelabel`, `pipelines/verify`: 2 mô hình + gold set → tự chấp nhận / cần rà soát / lỗi quy tắc.
5. `backend`: FastAPI + SQLite, tích hợp CVAT qua API; `frontend`: cổng web một người dùng.
