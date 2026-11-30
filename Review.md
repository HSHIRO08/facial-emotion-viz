# ĐÁNH GIÁ CHUYÊN SÂU PHẦN XỬ LÝ ẢNH

## 1. Phạm vi và kết luận tổng thể

Báo cáo này đánh giá trực tiếp các tệp hiện hành `src/preprocessing.py`, `src/face_pipeline.py`, `src/realtime_inference.py`, `src/dataset.py`, `src/config.py`, `src/evaluate.py`, `src/run_experiments.py` và kết quả trong `checkpoints/experiments/results.json`. Đây là đánh giá dựa trên mã nguồn và lần chạy thí nghiệm đã lưu, **không phải** kết luận từ việc kiểm thử webcam thật.

### Nhận định nhanh

| Tiêu chí | Đánh giá |
|---|---|
| Kiến trúc pipeline | Tốt: có hàm tiền xử lý dùng chung, cấu hình được đóng gói trong checkpoint |
| Tính nhất quán train/test | Khá: cùng thứ tự resize -> enhance -> normalize cho phần ảnh khuôn mặt đã crop |
| Khả năng đáp ứng thời gian thực | Tiềm năng tốt, nhưng **chưa được chứng minh end-to-end** |
| Xử lý khử nhiễu | Có thực hiện Gaussian/median/bilateral, nhưng preset enhanced chỉ dùng bilateral |
| Giữ biên khuôn mặt | Bilateral là lựa chọn hợp lý nhất trong ba bộ lọc không gian đã triển khai |
| Độ sâu thực nghiệm | Trung bình-khá: có baseline so với enhanced, nhưng chưa có ablation riêng cho denoise |
| Liên kết ML | Tốt ở mức tích hợp; chứng cứ lợi ích riêng của khử nhiễu chưa đủ |
| Liên kết trực quan hóa | Có xác suất, confusion matrix và lịch sử cảm xúc, nhưng thiếu trực quan hóa chất lượng ảnh/noise/đánh đổi |

**Kết luận:** Dự án đã vượt mức chỉ “gọi vài hàm OpenCV” về mặt tích hợp hệ thống: pipeline dùng chung cho huấn luyện, đánh giá và real-time; tham số được kiểm tra; checkpoint lưu cấu hình; có đo thời gian và so sánh mô hình. Tuy nhiên, để bảo vệ như một đề tài Xử lý ảnh ở mức học thuật, điểm yếu chính không nằm ở việc thiếu thuật toán mà nằm ở **thiếu thiết kế thực nghiệm chứng minh riêng tác dụng của từng bộ lọc**. Hiện tại `B_enhanced` gộp đồng thời alignment, bilateral filter và CLAHE, nên không thể quy cải thiện đo được cho riêng bilateral filter.

---

## 2. Tổng quan và kiến trúc pipeline xử lý ảnh

### 2.1. Luồng real-time hiện tại

Luồng thực tế được triển khai trong `src/realtime_inference.py` và `src/face_pipeline.py`:

```text
VideoCapture
  -> đọc frame BGR
  -> MediaPipe FaceLandmarker
  -> chuyển landmark chuẩn hóa sang tọa độ pixel
  -> ước lượng góc nghiêng theo đường nối hai mắt
  -> [nếu preset yêu cầu] xoay toàn frame và landmark
  -> tính bounding box từ landmark, thêm margin không đối xứng
  -> làm mượt bounding box bằng EMA
  -> crop vùng khuôn mặt
  -> BGR -> RGB
  -> resize về 112 x 112
  -> khử nhiễu theo cấu hình
  -> brightness/contrast (nếu bật)
  -> gamma correction (nếu bật)
  -> CLAHE trên kênh L của LAB (nếu bật)
  -> grayscale RGB (nếu bật)
  -> chia 255
  -> chuẩn hóa ImageNet
  -> HWC -> CHW float32
  -> mô hình ResNet18/MobileNetV2
  -> softmax
  -> EMA xác suất lớp
  -> chốt trạng thái mỗi 3 giây
```

Trong preset hiện hành:

- `baseline`: không align, không denoise, không CLAHE.
- `enhanced`: align, bilateral `d=5`, `sigmaColor=40`, `sigmaSpace=40`, CLAHE `clipLimit=2`, tile `8 x 8`.
- Giá trị mặc định trong cấu hình toàn cục là `PREPROCESS_PRESET = "baseline"`. Vì vậy, real-time chỉ dùng enhanced nếu checkpoint được huấn luyện bằng preset enhanced và checkpoint có metadata đúng; checkpoint cũ tự động rơi về baseline.

### 2.2. Luồng train/validation/test

Dataset đầu vào được giả định là ảnh khuôn mặt **đã crop sẵn**. Trong `src/dataset.py`:

```text
đọc ảnh BGR
  -> [nếu align] xoay ảnh theo landmark cache
  -> BGR -> RGB
  -> resize 112 x 112
  -> [train] flip / xoay nhẹ / đổi độ sáng
  -> enhance: denoise -> brightness/contrast -> gamma -> CLAHE -> grayscale
  -> normalize
  -> tensor CHW
```

Điểm tốt nhất về kiến trúc là checkpoint lưu đúng `preprocess_config`; do đó suy luận real-time và đánh giá không tự lấy preset mặc định khác với lúc train.

### 2.3. Đánh giá thứ tự xử lý

Thứ tự hiện tại có thể chấp nhận về mặt kỹ thuật, nhưng chưa tối ưu cho bài toán giữ chi tiết khuôn mặt.

#### Nên denoise trước hay sau crop?

Nên **phát hiện khuôn mặt trên frame gốc, sau đó crop rồi mới khử nhiễu vùng mặt ở độ phân giải gốc**. Lý do:

1. Lọc bilateral/median trên toàn frame làm tiêu tốn chi phí cho nền không dùng.
2. Landmark detector thường đã có bước làm mượt/resize nội bộ; đưa toàn frame đã blur mạnh có thể giảm độ tin cậy landmark.
3. Crop trước giúp tham số không gian của bộ lọc có ý nghĩa theo kích thước khuôn mặt thay vì theo độ phân giải toàn frame.

#### Nên denoise trước hay sau resize?

Pipeline hiện tại resize trước khi denoise. Thứ tự này đồng nhất giữa train và test, nhưng có hai vấn đề:

1. `cv2.resize` là một phép lấy mẫu lại, tự nó có thể làm loãng hoặc khuếch đại nhiễu. Nếu downsample, một bộ lọc nội suy đã làm mịn một phần; bilateral sau đó tác động lên dữ liệu đã mất thông tin tần số cao.
2. Kernel `d=5` được diễn giải trên ảnh đã resize cố định `112 x 112`. Một khuôn mặt chiếm 60 px hay 300 px trong frame đầu vào đều cho cùng kích thước kernel sau resize, nên kích thước vật lý/độ phân giải ban đầu bị mất. Đây là lựa chọn ổn định nhưng không tối ưu.

Thứ tự khuyến nghị cho trường hợp webcam:

```text
landmark -> align -> crop native-resolution face
-> denoise native crop
-> illumination correction/CLAHE
-> resize 112 x 112
-> normalize
```

Nếu mục tiêu giữ đúng công thức tái lập đã dùng trong kết quả hiện tại, không nên đổi thứ tự một mình ở real-time; phải thay đổi cả train, validation và test.

#### Quan hệ giữa denoise và CLAHE

Đặt denoise trước CLAHE là đúng nguyên tắc vì CLAHE có thể khuếch đại nhiễu cục bộ còn sót. Tuy nhiên, bilateral/CLAHE phải được ablation riêng để không nhầm tác dụng tăng tương phản thành tác dụng khử nhiễu.

#### Một điểm lệch phân phối còn tồn tại

Ảnh train là crop sẵn; alignment chỉ xoay ảnh gốc. Ở real-time, sau alignment hệ thống tính lại bbox từ landmark và crop theo margin. Do đó pipeline sau phần crop chưa hoàn toàn đồng phân phối hình học: train và webcam có thể chứa khác biệt về khoảng trống, cổ, tóc và nền ngay cả khi cùng dùng `enhanced`.

---

## 3. Phân tích chuyên sâu kỹ thuật khử nhiễu khuôn mặt

### 3.1. Bản chất nhiễu webcam

Webcam thiếu sáng thường không chỉ sinh nhiễu Gaussian thuần:

- **Shot noise (Poisson)**: phụ thuộc cường độ tín hiệu.
- **Read noise**: gần Gaussian, rõ hơn ở vùng tối.
- **Fixed-pattern noise và banding**: liên quan cảm biến/ISP.
- **Nhiễu nén MJPEG/H.264**: nhiễu khối và ringing quanh biên.
- **Salt-and-pepper/packet loss**: ít phổ biến hơn ở webcam ổn định nhưng vẫn có khi lỗi truyền.
- **Auto-exposure, white balance và temporal fluctuation**: làm cường độ toàn frame thay đổi theo thời gian.

Do đó, mô hình nhiễu đơn giản \(I = I_0 + \eta,\ \eta \sim N(0,\sigma^2)\) chỉ là xấp xỉ. Không thể khẳng định một bộ lọc là tối ưu chỉ vì webcảm có “nhiễu”.

### 3.2. So sánh Gaussian, Median và Bilateral

| Bộ lọc | Nhiễu phù hợp | Giữ biên | Rủi ro đối với khuôn mặt | Đánh giá |
|---|---|---|---|---|
| Gaussian | Nhiễu đọc gần Gaussian | Kém: biên và chi tiết đều bị làm mượt | Làm mềm khóe mắt, lông mày, môi và nếp nhăn | Baseline denoise đơn giản, tốc độ tốt |
| Median | Salt-and-pepper, outlier đơn pixel | Giữ biên bậc nhảy tốt hơn Gaussian | Làm biến dạng đường mảnh, texture da; lọc riêng từng kênh có thể đổi màu | Không phải lựa chọn chính nếu nhiễu chủ yếu Gaussian |
| Bilateral | Nhiễu nhỏ đồng thời có biên mạnh | Tốt đối với biên có chênh lệch màu lớn | Chi phí cao; có thể sinh staircase/cartoony; biên yếu vẫn bị xóa | Hợp lý nhất cho khuôn mặt trong ba lựa chọn hiện có |

Gaussian thực hiện phép tích chập tuyến tính:

\[
I_g(x)=\frac{1}{Z}\sum_{y}G_{\sigma}(x-y)I(y)
\]

Đặc tính tuyến tính làm nó không phân biệt biên thật với nhiễu. Vì vậy, bảo toàn đặc trưng biểu cảm chỉ được đảm bảo khi nhân và \(\sigma\) nhỏ.

Median thay từng pixel bằng trung vị vùng láng giềng. Nó rất hiệu quả với impulse nhưng không tối ưu cho nhiễu Gaussian. Nhân `5 x 5` trên ảnh khuôn mặt `112 x 112` cũng đủ lớn để xóa điểm sáng/đường da mảnh.

Bilateral kết hợp trọng số không gian và trọng số cường độ:

\[
I_b(x)=\frac{1}{Z_x}\sum_{y}
G_{\sigma_s}(\lVert x-y\rVert)
G_{\sigma_c}(\lVert I(x)-I(y)\rVert)I(y)
\]

Điểm lân cận chỉ đóng góp nhiều khi vừa gần về không gian vừa có cường độ giống pixel trung tâm. Đây là lý do bilateral giữ được biên mắt/mũi/môi tốt hơn Gaussian. Nhưng không nên mô tả bilateral là “không làm mất biên”: nếu biên có độ tương phản thấp so với `sigmaColor`, nó vẫn bị làm mượt.

### 3.3. Edge-preserving và đặc trưng biểu cảm

Với ResNet18 pretrain, phân loại cảm xúc dựa đồng thời vào:

- biên bậc thấp và cấu trúc toàn cục: mắt, miệng, cằm;
- texture/nếp nhăn cục bộ;
- gradient mật độ cao quanh khóe mắt, môi, lông mày;
- phân phối tương phản toàn ảnh.

Khử nhiễu quá mạnh làm tăng PSNR nhưng có thể giảm độ phân biệt lớp. Vì vậy, thước đo chất lượng ảnh truyền thống **không thể dùng đơn độc** làm mục tiêu tối ưu; phải tối ưu đồng thời chất lượng ảnh, độ nét và hiệu năng phân loại.

CLAHE trong pipeline có thể bù lại phần tương phản bị giảm, nhưng cũng có khả năng tái khuếch đại nhiễu còn lại. Việc chỉ nhìn thấy tăng accuracy ở cấu hình enhanced không đủ để kết luận bilateral là nguyên nhân.

### 3.4. Đánh giá tham số hiện tại

#### Bilateral: `d=5`, `sigmaColor=40`, `sigmaSpace=40`

- Đây là cấu hình nhẹ và hợp lý để bắt đầu.
- `d=5` tạo vùng lân cận 5 pixel theo đường kính; sau khi resize về 112, bán kính hiệu dụng chỉ khoảng 2 pixel. Điều này hạn chế khả năng làm mờ quá mạnh.
- `sigmaColor=40` trên thang 0-255 thuộc mức trung bình-rộng. Biên có chênh lệch cường độ lớn hơn khoảng 40 được bảo toàn tốt; chênh lệch nhỏ hơn có thể bị trộn.
- `sigmaSpace=40` lớn hơn kích thước hỗ trợ thực tế `d=5`, nên hầu như mọi điểm trong vùng 5 pixel có trọng số không gian gần nhau. Trong cấu hình này, `d` kiểm soát vùng ảnh mạnh hơn là `sigmaSpace`.
- Hai sigma có cùng giá trị là bình thường về số học, nhưng chúng không cùng đơn vị: một tham số đo độ khác màu, một tham số đo khoảng cách pixel.
- Chưa có căn cứ định lượng cho việc chọn 40, chẳng hạn grid search theo PSNR/SSIM hoặc phân tích độ nhạy.

Khuyến nghị khoảng thử ban đầu cho ROI `112 x 112`:

```text
d:               {3, 5, 7}
sigmaColor:      {20, 30, 40, 60}
sigmaSpace:      {1.5, 3, 5}
```

Không nên tăng `d` và cả hai sigma đồng thời mà không đo độ mờ; điều này có thể làm giảm đáng kể đặc trưng tần số cao.

#### Gaussian

`GaussianBlur(image, (5, 5), 0)` tự tính \(\sigma\) theo kernel; với kernel 5, độ lệch chuẩn xấp xỉ 1.1 pixel. Đây là mức smoothing tương đối vừa phải, nhưng vẫn mờ mọi hướng vô điều kiện.

#### Median

Kernel 5 không phù hợp để chạy mặc định trên toàn khuôn mặt vì ROI nhỏ. Nên thử trước `{3, 5}` và đánh giá riêng môi trường impulse noise. Median 3 thường là điểm bắt đầu an toàn hơn.

### 3.5. Hiệu năng real-time

Kết quả đã lưu:

| Cấu hình | Preprocess (ms/ảnh) | Model forward (ms/ảnh) | Tổng hai bước |
|---|---:|---:|---:|
| A baseline | 0.83 | 6.88 | 7.71 ms/ảnh |
| B enhanced | 3.16 | 7.92 | 11.08 ms/ảnh |
| C enhanced + geometric | 1.99 | 7.37 | 9.37 ms/ảnh |

Nếu chỉ cộng hai thành phần, theoretical throughput của A và B lần lượt khoảng:

\[
1000/7.71 \approx 130\ \text{FPS},\qquad
1000/11.08 \approx 90\ \text{FPS}
\]

Nhưng con số này **không chứng minh webcam chạy 90/130 FPS** vì:

1. chưa tính thời gian `cap.read`;
2. chưa tính MediaPipe FaceLandmarker;
3. chưa tính alignment, EMA bbox, tensor copy/copy-to-device;
4. forward được đo theo DataLoader batch size 8, khác với batch 1 real-time;
5. không tách thời gian từng bộ lọc;
6. chưa có warm-up, percentile, min/max, và thông tin CPU/GPU cụ thể;
7. lần đo không lặp lại nên chênh lệch C 1.99 ms so với B 3.16 ms dù cùng preset enhanced không thể dùng để kết luận nguyên nhân.

Do vậy chỉ nên phát biểu: **chi phí tiền xử lý riêng lẻ hiện thấp hơn đáng kể ngân sách 33 ms của mục tiêu 30 FPS và có tiềm năng real-time; vẫn cần benchmark end-to-end.**

Các chỉ số nên đo thêm:

```text
camera_read_ms
landmark_ms
alignment_bbox_ms
crop_ms
denoise_ms
illumination_ms
resize_ms
tensor_transfer_ms
model_forward_ms
total_frame_ms
display_ui_ms
```

Báo cáo ít nhất `mean`, `median`, `p95`, `p99`, FPS trung bình và tỷ lệ frame bị trễ. Nếu GPU có CUDA, cần đo đồng bộ GPU ở vị trí đúng hoặc kết quả timer CPU sẽ bỏ sót phần chạy bất đồng bộ.

---

## 4. Liên kết với môn Học máy nâng cao

### 4.1. Kết quả hiện có

Lần chạy trên 1.525 ảnh test:

| Cấu hình | Accuracy | Macro-F1 | Forward ms/ảnh | Preprocess ms/ảnh |
|---|---:|---:|---:|---:|
| A baseline | 0.7259 | 0.6838 | 6.88 | 0.83 |
| B enhanced | 0.7495 | 0.7011 | 7.92 | 3.16 |
| C enhanced + geometric | 0.7941 | 0.7374 | 7.37 | 1.99 |

So với A:

- B tăng khoảng **2.36 điểm phần trăm accuracy** và **1.73 điểm phần trăm macro-F1**.
- C tăng khoảng **6.82 điểm phần trăm accuracy** và **5.36 điểm phần trăm macro-F1**.

Đây là tín hiệu tích cực cho tổ hợp pipeline enhanced, nhưng không phải bằng chứng riêng cho denoise.

### 4.2. Confounding biến

B khác A ở ba thành phần:

1. alignment;
2. bilateral denoise;
3. CLAHE.

Vì vậy không thể quyết định thành phần nào tạo ra chênh lệch. Còn C vừa có B vừa có nhánh đặc trưng hình học và thay đổi kiến trúc classifier, nên không phản ánh trực tiếp chất lượng khử nhiễu.

Thiết kế ablation tối thiểu nên là:

```text
N: baseline
G: baseline + Gaussian
M: baseline + median
B: baseline + bilateral
C: baseline + CLAHE
A: baseline + alignment
AC: baseline + alignment + CLAHE
ABC: alignment + bilateral + CLAHE
```

Giữ nguyên seed, split, backbone, freeze policy, augmentation, số epoch và lớp trọng số.

### 4.3. Rủi ro mất đặc trưng tần số cao

Khử nhiễu không miễn phí. Việc tăng PSNR có thể làm giảm thông tin gradient quanh mắt/miệng, đặc biệt trên các lớp nhỏ. Kết quả hiện tại cũng cho thấy:

- Happiness F1 giảm từ 0.7216 (A) xuống 0.6761 (B).
- Fear F1 giảm từ 0.6296 (A) xuống 0.5143 (B).
- Sadness tăng mạnh 0.5323 -> 0.6909, nhưng lớp chỉ có 39 mẫu test.

Fear chỉ có 18 mẫu test. Vì vậy biến động theo lớp là cảnh báo rõ ràng: macro accuracy tổng thể tốt hơn không có nghĩa mọi biểu cảm đều tốt hơn. Cần báo cáo confidence interval hoặc bootstrap.

### 4.4. Train/test preprocessing consistency

Mặt tích cực:

- cùng `preprocess_face` cho phần crop ở evaluate/real-time;
- cùng `enhance_face`, `normalize_face` ở dataset train;
- metadata tiền xử lý được lưu trong checkpoint;
- normalization ImageNet phù hợp với ResNet18 pretrain.

Khoảng cách miền còn lại:

- train là ảnh đã crop, webcam trải qua detect/crop từ frame lớn;
- train được alignment gần như không đáng kể nếu dataset đã thẳng mặt, webcam lại có pose/roll lớn;
- chưa có augmentation mô phỏng noise webcam/JPEG/low-light;
- chưa có dataset test webcam có ground-truth;
- chưa chứng minh tham số denoise cố định robust qua camera, ánh sáng và độ nén khác nhau.

Kết quả đúng nhất để báo cáo là: **pipeline enhanced cải thiện kết quả trên một split và một seed**, nhưng chưa đủ để khẳng định khử nhiễu cải thiện khả năng tổng quát lên webcam.

### 4.5. Đề xuất kiểm định ML

Mỗi cấu hình nên chạy ít nhất 3-5 seed hoặc cross-validation theo nhóm. Báo cáo thêm:

- mean và standard deviation của accuracy/macro-F1;
- paired bootstrap hoặc permutation test giữa A và B trên cùng test samples;
- macro-F1 và per-class F1 kèm độ không chắc chắn;
- calibration: ECE, NLL hoặc Brier score;
- độ ổn định thời gian: temporal label flip rate và standard deviation của xác suất tối đa.

Nếu chỉ có một webcam không có nhãn, temporal flip rate vẫn là thước đo no-reference hữu ích để kiểm tra smoothing/denoise.

---

## 5. Liên kết với môn Phân tích và trực quan hóa dữ liệu

### 5.1. Dữ liệu hiện đã có

Dự án hiện đã tạo nền tảng tốt:

- confusion matrix;
- accuracy, precision, recall, F1 theo lớp;
- thời gian tiền xử lý và model forward;
- biểu đồ xác suất 6 lớp trên giao diện real-time;
- lịch sử cảm xúc vào CSV;
- kết quả A/B/C trong JSON.

### 5.2. Chỉ số xử lý ảnh nên thêm

#### Với ảnh tham chiếu sạch trong benchmark tổng hợp

- **PSNR**: đo sai lệch pixel, dễ tăng khi smooth quá mức và không phản ánh tốt cảm nhận.
- **SSIM/MS-SSIM**: đo luminance/contrast/structure, phù hợp hơn PSNR.
- **Edge preservation index (EPI)** hoặc tương quan gradient Canny/Sobel.
- **Laplacian variance trước/sau**: đại diện độ nét thô; cần so sánh cùng ROI khuôn mặt.
- **High-frequency energy ratio**: năng lượng phổ FFT ở vòng tần số cao trước/sau.
- **BIAS residual mean và residual standard deviation**: \(R=\lvert I_{\text{noisy}}-I_{\text{denoised}}\rvert\).

#### Với webcam không có ảnh sạch

- **Laplacian variance theo frame** để theo dõi mờ quá mức;
- **NIQE/BRISQUE** nếu dependency và mô hình chất lượng được kiểm soát;
- **entropy của gradient/edge density**;
- **residual dynamic range**;
- **temporal variance của ROI đã align**;
- **label flip rate, class-probability jitter, confidence mean/std**.

### 5.3. Biểu đồ nên đưa vào báo cáo

1. **Ảnh cùng ROI dưới 4 chế độ:** raw, Gaussian, median, bilateral; đặt crop mắt-miệng phóng to.
2. **Residual map \(R\):** bản đồ chênh lệch cho thấy bộ lọc đã loại bỏ gì. Nếu residual chứa biên mắt/miệng, bộ lọc đã làm mất thông tin.
3. **Histogram RGB/L** trước-sau; phân biệt histogram toàn crop và vùng mắt-miệng.
4. **Bar plot PSNR/SSIM/EPI** theo bộ lọc và theo mức noise.
5. **Pareto scatter:** trục x `denoise_ms`, trục y `SSIM` hoặc macro-F1; màu thể hiện bộ lọc, kích thước điểm là tham số kernel.
6. **Heatmap tham số:** `sigmaColor` x `sigmaSpace`, màu là SSIM - hoặc F1 sau khi huấn luyện.
7. **FPS vs accuracy/F1**: chỉ dùng nếu đã đo end-to-end cùng phần cứng.
8. **Temporal stability:** time-series confidence và label flip rate trước/sau EMA/denoise.

Một nhận xét trực quan hóa quan trọng: đừng gộp các chỉ số có đơn vị khác nhau thành một biểu đồ thanh duy nhất. Hãy chuẩn hóa hoặc dùng panel riêng; đồng thời giữ nguyên giá trị thật trong bảng.

---

## 6. Các cải tiến học thuật cụ thể

### 6.1. Thiết kế benchmark khử nhiễu có ground truth

Mục tiêu: đánh giá riêng khả năng khử nhiễu thay vì chỉ dựa vào accuracy cuối.

Quy trình:

1. Lấy ảnh validation/test sạch đã có.
2. Tiêm nhiễu ở nhiều mức:
   - Gaussian \(\sigma \in \{5,10,20,30\}\);
   - salt-and-pepper \(p \in \{0.5\%,1\%,3\%\}\);
   - JPEG quality \(q \in \{30,50,70\}\);
   - low-light shot/read noise gần Poisson-Gaussian.
3. Chạy Gaussian, median, bilateral trên đúng ảnh.
4. Tính PSNR, SSIM, Laplacian variance, edge correlation và thời gian.
5. Đánh giá model đã train để báo cáo macro-F1 theo severity.

Đo thời gian từng bộ lọc nên warm-up và lặp:

```python
import time
import cv2
import numpy as np

def benchmark_filter(image: np.ndarray, fn, repeats: int = 100) -> dict:
    for _ in range(10):
        fn(image)

    samples = []
    for _ in range(repeats):
        start = time.perf_counter()
        output = fn(image)
        samples.append((time.perf_counter() - start) * 1000.0)

    return {
        "mean_ms": float(np.mean(samples)),
        "median_ms": float(np.median(samples)),
        "p95_ms": float(np.percentile(samples, 95)),
    }, output
```

Điều này nâng phần đồ án từ “bộ lọc chạy được” lên “bộ lọc được lựa chọn theo tiêu chí định lượng”.

### 6.2. Grid search tham số theo tiêu chí đa mục tiêu

Không tối ưu chỉ SSIM hoặc chỉ F1. Một cách đơn giản, cân bằng:

\[
J=\alpha\cdot\mathrm{SSIM}
+\beta\cdot\mathrm{EPI}
+\gamma\cdot\mathrm{MacroF1}
-\lambda\cdot\frac{t}{t_{\max}}
\]

Trong đó \(t\) là thời gian khử nhiễu và \(EPI\) là chỉ số giữ biên. Hệ số phải được công bố và thử sensitivity analysis.

Đối với bilateral, tạo bộ tham số:

```python
configs = [
    {"d": d, "sigma_color": sc, "sigma_space": ss}
    for d in (3, 5, 7)
    for sc in (20, 30, 40, 60)
    for ss in (1.5, 3.0, 5.0)
]
```

Kết quả nên vẽ Pareto front và chọn cấu hình không bị cấu hình khác trội về cả chất lượng lẫn thời gian.

### 6.3. Ước lượng nhiễu và điều chỉnh sigma thích nghi

Tham số cố định chỉ phù hợp một điều kiện sáng. Một cách nâng cấp thực tế là ước lượng độ lệch chuẩn nhiễu từ vùng chi tiết cao bằng median absolute deviation:

\[
\hat{\sigma}
=\frac{\operatorname{median}(|D I|)}
{0.6745},\quad
D=[-1\ 2\ -1]
\]

Ví dụ mã khái niệm trên kênh luminance:

```python
def estimate_noise_sigma(image_rgb: np.ndarray) -> float:
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    high = cv2.Laplacian(gray, cv2.CV_32F, ksize=3)
    med = np.median(np.abs(high - np.median(high)))
    return float(med / 0.6745 / 2.0)

sigma_hat = estimate_noise_sigma(face_rgb)
sigma_color = float(np.clip(2.0 * sigma_hat, 15.0, 60.0))
denoised = cv2.bilateralFilter(face_rgb, 5, sigma_color, 3.0)
```

Đây không phải estimator tối ưu cho mọi loại noise, nhưng cho phép trình bày mô hình toán học rõ ràng. Trước khi dùng trong sản phẩm, cần kiểm tra:

- estimator nhận nhầm nếp mắt/texture là noise;
- tham số có ổn định theo thời gian hay dao động;
- `sigma_color` thích nghi có cải thiện accuracy hơn tham số cố định;
- overhead có làm mất lợi ích latency hay không.

---

## 7. Ba câu hỏi phản biện khó và hướng trả lời

### Câu 1. “Bilateral filter đã thực sự gây ra cải thiện accuracy, hay là CLAHE/alignment?”

**Bẫy:** Trả lời rằng B enhanced tốt hơn A nên bilateral có ích.

**Hướng trả lời chuẩn xác:**

> Kết quả hiện tại chỉ chứng minh tổ hợp alignment + bilateral + CLAHE tốt hơn baseline trên một split/seed. Ba thành phần bị confound nên chưa thể gán độc lập phần đóng góp của bilateral. Để chứng minh phải chạy factorial ablation hoặc tối thiểu các cấu hình chỉ bilateral, chỉ CLAHE, chỉ alignment và các tổ hợp, giữ nguyên seed/split/augmentation/backbone. Sau đó lặp nhiều seed, báo cáo mean/std, macro-F1 từng lớp và paired bootstrap.

Điểm cộng nếu thừa nhận phần kết quả hiện có chưa đủ mạnh thay vì diễn giải quá mức.

### Câu 2. “Bilateral là edge-preserving, vậy tại sao nó có thể làm hại nhận diện cảm xúc?”

**Hướng trả lời chuẩn xác:**

> Bilateral chỉ bảo toàn biên có khác biệt cường độ đủ lớn so với `sigmaColor`. Các nếp nhăn, texture da và biên yếu quanh mắt/môi có thể vẫn bị làm mượt nếu low-contrast hoặc `sigmaColor` quá lớn. Trọng số không gian và cường độ không phân biệt hoàn hảo signal và noise. Khi kernel hợp nhất các vùng cường độ tương tự, mô hình có thể nhận được ảnh ít nhiễu nhưng mất đặc trưng tần số cao. Cần kiểm soát bằng residual map, SSIM/EPI, Laplacian variance và F1 theo lớp, không tối ưu riêng PSNR.

### Câu 3. “PSNR/SSIM của webcam được tính như thế nào khi không có ảnh sạch?”

**Hướng trả lời chuẩn xác:**

> Không thể tính PSNR/SSIM thật với webcam nếu không có ảnh tham chiếu căn chỉnh từng pixel. Với webcam, có thể dùng benchmark tổng hợp để tính PSNR/SSIM bằng ảnh sạch đã biết, đồng thời dùng no-reference metrics, gradient/Laplacian, temporal variance và model stability cho dữ liệu thật. Nếu muốn reference quality trong webcam, phải thiết lập capture có điều kiện kiểm soát, đồng thời thu ảnh reference, nhưng cần căn chỉnh hình học, exposure và timing để tránh so sánh sai lệch.

---

## 8. Khuyến nghị ưu tiên trước khi bảo vệ

### Bắt buộc nếu muốn kết luận học thuật vững

1. Tách ablation `none`, `gaussian`, `median`, `bilateral` khi giữ alignment/CLAHE cố định.
2. Thêm benchmark noise tổng hợp và báo cáo PSNR/SSIM/EPI/độ nét.
3. Lặp tối thiểu 3 seed hoặc folds; báo cáo độ biến động, đặc biệt fear/sadness.
4. Đo latency end-to-end trên webcam thay vì chỉ cộng preprocess và forward từ offline.
5. Kiểm tra phân phối crop train và webcam để giảm domain shift.

### Nên làm để nâng điểm trực quan hóa

1. Pareto plot quality-FPS hoặc F1-latency.
2. Heatmap tham số bilateral.
3. Residual map và zoom mắt/môi trước-sau.
4. Time-series confidence và label flip rate.
5. Đồ thị PSNR/SSIM suy giảm theo severity noise.

### Phát biểu khoa học nên sử dụng

> “Trên split và seed đã chạy, pipeline enhanced kết hợp alignment, bilateral filtering và CLAHE cho kết quả tốt hơn baseline về accuracy và macro-F1. Tuy nhiên, do các biến xử lý được thay đổi đồng thời và dataset chưa mô phỏng webcam, bằng chứng hiện tại chưa cô lập được đóng góp riêng của bilateral filter. Tiếp tục cần ablation, multi-seed và benchmark noise end-to-end để khẳng định tính tổng quát.”

Phát biểu này thận trọng, phản ánh đúng dữ kiện và được hội đồng đánh giá cao hơn việc khẳng định rằng “bilateral luôn tăng accuracy”.