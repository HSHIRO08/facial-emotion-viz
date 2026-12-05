# facial-emotion-viz — Facial Expression Recognition (ảnh tĩnh, 2D-CNN / Transfer Learning)

Dự án nhận dạng **biểu cảm khuôn mặt** từ ảnh tĩnh (macro-expression: happiness, disgust,
repression, surprise, fear, sadness), sử dụng model **2D-CNN** hoặc **backbone pretrain
(ResNet18/MobileNetV2) qua Transfer Learning** huấn luyện trên tập ảnh khuôn mặt đã crop sẵn.

> Lưu ý: hướng ban đầu của dự án là Micro-Expression Recognition theo chuỗi khung hình
> (3D-CNN + LSTM), nhưng dữ liệu thực tế hiện có (`data/raw/<label>/*.jpg`) là các ảnh tĩnh
> độc lập, không có thông tin clip/thứ tự thời gian — không đủ để huấn luyện model
> spatio-temporal. Dự án đã chuyển sang hướng macro-expression (ảnh tĩnh) để phù hợp với
> dữ liệu đang có. Nếu sau này có dataset video micro-expression chuẩn (CASME II/SAMM/SMIC,
> giữ nguyên thứ tự frame theo từng clip), có thể khôi phục hướng spatio-temporal.

## Mục tiêu đề tài

**Cải thiện nhận diện cảm xúc khuôn mặt bằng các kỹ thuật tiền xử lý và trích chọn đặc trưng ảnh.**
So sánh công bằng 3 cấu hình (cùng dữ liệu, seed, siêu tham số):

- **A – baseline:** resize + chuẩn hoá (pipeline gốc).
- **B – enhanced:** căn chỉnh khuôn mặt theo mắt + khử nhiễu bilateral + CLAHE (+ gamma tuỳ chọn).
- **C – enhanced + geometric:** B + đặc trưng hình học từ landmark, ghép với embedding của CNN.

## Pipeline xử lý

```
ảnh/frame BGR -> MediaPipe landmarks -> căn chỉnh (xoay theo mắt) -> crop -> resize
  -> [train: flip/xoay/độ sáng] -> khử nhiễu -> CLAHE -> gamma -> chuẩn hoá ImageNet
  -> ResNet18 (+ nhánh MLP đặc trưng hình học nếu bật) -> softmax
```

Cùng một hàm `preprocessing.preprocess_face` được dùng ở train, validation, evaluate và real-time.

| Kỹ thuật | Vì sao hữu ích cho nhận diện cảm xúc |
|---|---|
| Căn chỉnh theo mắt (xoay quanh tâm hai mắt) | Loại bỏ nghiêng đầu để cùng một biểu cảm có hình dạng nhất quán |
| Bilateral/Gaussian/median | Giảm nhiễu cảm biến webcam nhưng bilateral giữ biên (nếp nhăn, môi) |
| CLAHE (kênh L của LAB) | Tăng tương phản cục bộ cho nếp nhăn/miệng khi ánh sáng kém, giữ nguyên màu |
| Gamma / độ sáng-tương phản | Bù ảnh quá tối/sáng (mặc định gamma = 1.0, tức tắt) |
| Đặc trưng hình học | Độ mở mắt/miệng, vị trí lông mày: cụ thể, diễn giải được, không phụ thuộc khoảng cách camera |

**Đặc trưng hình học** (`src/geometric_features.py`, 13 giá trị + 1 cờ hợp lệ): EAR trung bình và bất đối xứng,
tỉ lệ mở miệng, chiều rộng miệng/khoảng cách mắt, độ nâng khoé miệng, khoảng cách lông mày–mắt, độ dốc lông mày,
khoảng cách hai đầu mày, chiều rộng mắt, tỉ lệ mũi–miệng và miệng–cằm. Tất cả chia cho kích thước khuôn mặt hoặc
khoảng cách hai mắt, trung bình trái/phải nên bất biến theo tỉ lệ, xoay và lật. Thiếu landmark thì vector = 0 và cờ = 0.

## Cấu trúc thư mục

```
facial-emotion-viz/
├── src/
│   ├── config.py                  # Đường dẫn, nhãn, hyperparameter, preset tiền xử lý
│   ├── preprocessing.py           # PreprocessConfig + resize/denoise/CLAHE/gamma/normalize
│   ├── alignment.py               # Căn chỉnh theo mắt, kẹp bbox, xử lý landmark lỗi
│   ├── geometric_features.py      # Đặc trưng hình học + FeatureStats (chuẩn hoá)
│   ├── face_pipeline.py           # frame + landmark -> đầu vào model (dùng cho real-time)
│   ├── emotion_state.py           # Trạng thái ổn định theo thời gian + ghi lịch sử CSV
│   ├── landmark_cache.py          # Tính trước landmark cho cả dataset (cache .npz)
│   ├── image_io.py                # Đọc ảnh đường dẫn Unicode, đường dẫn tương đối
│   ├── checkpoint_io.py           # Lưu/nạp checkpoint kèm metadata tiền xử lý
│   ├── face_landmarks.py          # MediaPipe FaceLandmarker
│   ├── dataset.py                 # Dataset (ảnh, đặc trưng, nhãn)
│   ├── model.py                   # CNN/ResNet18 và HybridEmotionNet
│   ├── train.py                   # Huấn luyện (seed, early stopping, macro-F1)
│   ├── evaluate.py                # accuracy, P/R/F1, confusion matrix, thời gian suy luận
│   ├── run_experiments.py         # Chạy A/B/C và lưu results.csv/json
│   ├── realtime_inference.py      # Webcam real-time
│   └── build_manifest_template.py # Chia train/val/test theo nhóm (không rò rỉ)
├── tests/test_pipeline.py         # Unit test (không cần webcam)
├── data/raw/<label>/*.jpg, data/processed/
├── checkpoints/                   # best_model.pt (cũ), experiments/ (kết quả A/B/C)
├── requirements.txt
└── README.md
```

## Cài đặt

```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

### API suy luận riêng (chưa tích hợp Veltra)

API này **chưa có cơ chế đồng thuận cho cuộc gọi** và chưa được Veltra sử dụng; không kết nối nó
với người dùng cuối cho tới khi phía Veltra kiểm tra đồng thuận và quyền truy cập trên server.
Chỉ chạy với checkpoint đáng tin cậy (PyTorch load checkpoint không đáng tin cậy có thể không an toàn).
Chọn checkpoint tường minh, ví dụ checkpoint A được huấn luyện trên split theo nhóm:

```powershell
$env:EMOTION_CHECKPOINT = "checkpoints\experiments\A_baseline\best_model.pt"
$env:EMOTION_API_SECRET = "<chuoi-bi-mat-ngau-nhien-it-nhat-32-byte>"
python src\inference_api.py
```

Server chỉ nghe `127.0.0.1:8765` (`EMOTION_API_PORT` để đổi cổng). Không đưa secret vào
frontend. Nếu backend và inference chạy trên các máy khác nhau, cần một kênh mạng riêng dùng TLS
được xác thực, ví dụ reverse proxy HTTPS chỉ cho backend truy cập; không công khai cổng này.
Secret phải được tạo ngẫu nhiên và quản lý ngoài mã nguồn. Cấu hình hạ tầng, proxy và access log
không được ghi body, Authorization hoặc kết quả.

`POST /infer` nhận body JPEG (`Content-Type: image/jpeg`, `Authorization: Bearer <secret>`);
giới hạn 1.000.000 byte, 1920 mỗi chiều và 2.073.600 pixel. JSON trả `status` là `ok`,
`uncertain`, hoặc `no_face`; `label` là lớp model hoặc null, `confidence` là xác suất hoặc null.
Kết quả là dự đoán biểu cảm, không phải kết luận cảm xúc. API không ghi ảnh hay kết quả;
giới hạn 30 request/phút và một inference đồng thời, theo từng process. Các giới hạn này không
được chia sẻ giữa nhiều instance: cần giới hạn và kiểm soát truy cập tập trung tại proxy. Một
request đã tới model có thể tiếp tục xử lý sau khi kết nối bị hủy.

Kiểm thử: `python -m unittest discover -s tests -p "test_inference_api.py" -v`.

> Lưu ý: dùng Python 3.10–3.12 (một số phiên bản mediapipe/torch chưa hỗ trợ Python 3.13+
> trên Windows tại thời điểm viết). Cài PyTorch bản GPU (CUDA) riêng theo hướng dẫn tại
> https://pytorch.org/get-started/locally/ nếu có GPU, để tăng tốc huấn luyện.

## Quy trình

### 1. Chuẩn bị dataset

Đặt ảnh khuôn mặt đã crop sẵn vào `data/raw/<label>/`, với `<label>` khớp đúng tên trong
`config.CLASS_LABELS` (disgust, happiness, repression, surprise, fear, sadness).
Tên file ảnh không quan trọng. Sau đó chạy:

```bash
python src/build_manifest_template.py
```

để chia train/val/test (~71/14/14) bằng `StratifiedGroupKFold`. Các ảnh `xxx (1).jpg`, `xxx (2).jpg`
là biến thể của cùng một ảnh nguồn nên được gom thành một nhóm (nhãn + tên gốc) và không bao giờ bị tách
giữa các tập. Manifest cũ được sao lưu vào `data/processed/legacy/`; manifest mới dùng đường dẫn tương đối.

> **Rò rỉ dữ liệu ở split cũ:** split ngẫu nhiên cũ đặt nhiều ảnh cùng nhóm vào cả train và test, nên
> `checkpoints/best_model.pt` (train trên split cũ) cho kết quả cao giả tạo và **không so sánh được** với kết quả mới.

Tuỳ chọn (cần cho căn chỉnh theo cache và cấu hình C), mất vài phút:

```bash
cd src
python landmark_cache.py
```

### 2. Huấn luyện

```bash
python train.py --preset enhanced --geometric --epochs 12 --patience 4 --checkpoint ../checkpoints/my_model.pt
```

`--preset baseline|enhanced`, `--geometric` bật nhánh đặc trưng hình học. Metadata tiền xử lý được lưu trong
checkpoint; checkpoint cũ không có metadata sẽ dùng baseline.

### 3. Đánh giá

```bash
python evaluate.py --checkpoint ../checkpoints/my_model.pt
```

In accuracy, precision/recall/F1 (macro/weighted/từng lớp), thời gian suy luận; lưu `confusion_matrix.png`
và `test_metrics.json`.

### 3b. So sánh A/B/C

```bash
python run_experiments.py --epochs 12 --patience 4
```

Kết quả: `checkpoints/experiments/results.csv|json` và thư mục từng thí nghiệm. Xem phần *Kết quả thực nghiệm*.

### 4. Suy luận real-time qua webcam

```bash
python realtime_inference.py --checkpoint ../checkpoints/best_model.pt
```

Mỗi khung hình webcam đi qua pipeline của checkpoint (căn chỉnh, tiền xử lý, đặc trưng hình học nếu có).
Xác suất và bbox được làm mượt bằng EMA; mất khuôn mặt thì xoá trạng thái ("No face detected").
Màn hình hiển thị chế độ tiền xử lý, thời gian đến lần cập nhật kế tiếp và "Uncertain" khi
độ tin cậy dưới `REALTIME_CONFIDENCE_THRESHOLD`. Có thể giảm tải bằng `REALTIME_INFERENCE_STRIDE`. Cửa sổ hiển thị tự co vừa màn hình (`MAX_DISPLAY_WIDTH/HEIGHT`
trong `realtime_inference.py`), trạng thái cảm xúc được giữ cố định trong 3 giây trước khi
được cập nhật lại (điều chỉnh bằng `EMOTION_UPDATE_INTERVAL_SECONDS` trong `src/config.py`).
Có nút **Start/Pause** (bấm chuột ở góc dưới trái) để tạm
dừng/tiếp tục xử lý video. Nhấn `q` để thoát, `s` để bật/tắt ghi lịch sử cảm xúc ra
`checkpoints/emotion_history.csv`.

## Kiến trúc model

Cấu hình qua `config.USE_TRANSFER_LEARNING`:

- **`True` (mặc định, khuyến nghị cho dataset nhỏ):** dùng backbone `BACKBONE_NAME`
  (`resnet18` hoặc `mobilenet_v2`) đã pretrain trên ImageNet, thay lớp FC cuối bằng
  classifier `NUM_CLASSES` lớp. `FREEZE_BACKBONE = True` nghĩa là chỉ huấn luyện lớp
  classifier cuối (fine-tune nhanh, ít overfit); đặt `False` để fine-tune toàn bộ backbone.
  Ảnh được chuẩn hoá theo thống kê ImageNet (`IMAGENET_MEAN`/`IMAGENET_STD`) để khớp với
  phân phối dữ liệu backbone đã học.
- **`False`:** dùng `FacialExpressionCNN` tự thiết kế, học from scratch:

```
Ảnh khuôn mặt (B, C, H, W)
        │
        ▼
  4 khối Conv2D + BatchNorm + ReLU + MaxPool (32 -> 64 -> 128 -> 256 kênh)
        │
        ▼
  Global Average Pooling
        │
        ▼
  Fully-Connected Classifier -> logits (B, NUM_CLASSES)
```

**Model lai (`HybridEmotionNet`, `--geometric`):** embedding của backbone được nối với đầu ra MLP (14 -> 32)
của vector đặc trưng hình học trước lớp phân loại cuối. Kiến trúc baseline không đổi nên checkpoint cũ vẫn nạp được.

## Cấu hình chính (`src/config.py`)

| Tên | Ý nghĩa |
|---|---|
| `PREPROCESS_PRESET`, `PREPROCESS_PRESETS` | Preset `baseline` (không xử lý thêm) và `enhanced` (align + bilateral + CLAHE) |
| `USE_GEOMETRIC_FEATURES`, `GEOMETRIC_HIDDEN_DIM` | Bật/kích thước nhánh đặc trưng hình học |
| `MAX_ALIGN_ROLL_DEGREES` | Góc nghiêng lớn hơn ngưỡng này coi là landmark lỗi, không xoay |
| `EMOTION_UPDATE_INTERVAL_SECONDS` | Thời gian giữ một trạng thái cảm xúc cố định |
| `REALTIME_CONFIDENCE_THRESHOLD`, `PROB_SMOOTHING_ALPHA`, `BBOX_SMOOTHING_ALPHA` | Ngưỡng tin cậy và làm mượt |
| `REALTIME_INFERENCE_STRIDE`, `CAMERA_MAX_CONSECUTIVE_FAILURES` | Giảm tải suy luận; dừng khi camera lỗi |
| `RANDOM_SEED`, `SPLIT_NUM_FOLDS`, `EXPERIMENT_DIR` | Tái lập, chia dữ liệu, nơi lưu thí nghiệm |

Giá trị không hợp lệ (ví dụ kernel chẵn, gamma <= 0) gây `ValueError` rõ ràng.

## Kết quả thực nghiệm

Test set 1525 ảnh (split theo nhóm, không rò rỉ), seed 42, CPU, 12 epoch (backbone ResNet18 đóng băng, early
stopping patience 4; cả ba đều chọn epoch 12, tức vẫn chưa hội tụ hoàn toàn). Nguồn: `checkpoints/experiments/results.csv`.

| Cấu hình | Accuracy | Macro-P | Macro-R | Macro-F1 | Weighted-F1 | Forward (ms/ảnh) | Tiền xử lý (ms/ảnh) |
|---|---|---|---|---|---|---|---|
| A baseline | 0.7259 | 0.6391 | 0.7975 | 0.6838 | 0.7301 | 6.9 | 0.8 |
| B enhanced | 0.7495 | 0.6575 | 0.8259 | 0.7011 | 0.7526 | 7.9 | 3.2 |
| C enhanced + geometric | 0.7941 | 0.6902 | 0.8668 | 0.7374 | 0.7991 | 7.4 | 2.0 |

F1 theo lớp (A / B / C): disgust 0.737 / 0.796 / 0.819; happiness 0.722 / 0.676 / 0.783; repression 0.770 / 0.769 / 0.820;
surprise 0.713 / 0.760 / 0.786; fear 0.630 / 0.514 / 0.571; sadness 0.532 / 0.691 / 0.645.

Nhận xét thận trọng: B và C cao hơn A về accuracy/macro-F1 trong lần chạy này, nhưng đây là **một seed, một split**,
và fear (18 ảnh test) / sadness (39 ảnh) quá ít nên F1 các lớp này dao động mạnh; chưa có kiểm định ý nghĩa thống kê.
Góc nghiêng trong dataset rất nhỏ (|roll| trung bình ~0.5°) nên căn chỉnh gần như không đổi ảnh huấn luyện;
lợi ích của nó chủ yếu kỳ vọng ở webcam, chưa được đo ở đây. Chưa tách riêng đóng góp của từng bước (ablation).

## Kiểm thử

```bash
.venv\Scripts\python.exe -m unittest discover -s tests
```

27 test dùng dữ liệu tổng hợp (tiền xử lý, căn chỉnh, bbox, đặc trưng, model, trạng thái ổn định, CSV, split không rò rỉ);
không cần webcam, MediaPipe hay GPU.

## Hạn chế và hướng phát triển

- Một seed, một split; nên lặp nhiều seed/fold và thêm ablation (chỉ CLAHE, chỉ denoise...).
- Lớp fear và sadness rất ít mẫu; đã dùng class weight nhưng nên thu thập thêm dữ liệu.
- Backbone đóng băng và chỉ 12 epoch vì chạy CPU; fine-tune nhiều epoch có thể đổi kết luận.
- Dataset đã crop sẵn và gần như thẳng mặt, khác với điều kiện webcam; chưa có tập đánh giá webcam.
- Chưa kiểm thử real-time với camera thật (chỉ kiểm thử logic bằng dữ liệu tổng hợp).
- Hướng mở rộng: HOG/LBP, đặc trưng cạnh (Canny/Sobel) vùng mắt-miệng, fine-tune toàn bộ backbone.
