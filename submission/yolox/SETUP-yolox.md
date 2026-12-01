# Thử thách Bonus · YOLOX-tiny trên Runtime 2026 (`Python 3.12.2` + `PyTorch 2.14.1+cu126`)

Tài liệu này ghi lại đầy đủ nguồn tải, phiên bản môi trường, **từng lỗi thực tế** khi chạy [YOLOX 0.3.0](https://github.com/Megvii-BaseDetection/YOLOX/releases/tag/0.3.0) trên runtime GPU hiện đại (`Windows 11`, `RTX 3060`), kết quả tối ưu inference (chỉ rõ nút thắt CPU/GPU) và đối chiếu **ONNX Runtime GPU (`CUDAExecutionProvider`)**.

---

## 1. Nguồn dữ liệu, phiên bản & Cách dựng môi trường tái lập (+2)

### Nguồn chính thức & vị trí lưu (không commit vào Git nhờ `.gitignore` bỏ qua `data/`)
- **Source YOLOX tag `0.3.0`:** `https://github.com/Megvii-BaseDetection/YOLOX/archive/refs/tags/0.3.0.tar.gz` → giải nén tại `data/yolox/YOLOX-0.3.0/`
- **Weights `yolox_tiny.pth` (release `0.1.1rc0`, `40,755,013 bytes`):** `https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_tiny.pth` → lưu tại `data/yolox/yolox_tiny.pth`
- **Ảnh kiểm thử mẫu:** `data/yolox/YOLOX-0.3.0/assets/dog.jpg` (từ tag `0.3.0`)
- **Script benchmark & kết quả:** [bench_yolox.py](bench_yolox.py) → [bench_yolox.json](../../results/yolox/bench_yolox.json)

### Phiên bản runtime đo được
- **GPU & Driver:** `NVIDIA GeForce RTX 3060` (`12288 MiB`, `sm_86`), Driver `610.88`, Windows 11 `AMD64`
- **Python & Core DL:** `Python 3.12.2`, `torch==2.14.1+cu126`, `torchvision==0.29.1+cu126`, `numpy==2.5.5`
- **Gói inference & ONNX tối thiểu đã cài:** `tabulate==0.10.0`, `loguru==0.8.0`, `thop==0.1.1.post2209072238`, `tqdm==4.70.1`, `opencv-python-headless==5.1.0.95`, `onnx==1.23.2`, `onnxscript==0.7.2`, `onnxruntime-gpu==1.23.2`

### Từng lỗi thực tế gặp phải & Cách khắc phục

1. **`requirements.txt` của YOLOX 0.3.0 không tương thích với Python 3.12 + CUDA 12.6:**
   - *Hiện tượng:* `YOLOX-0.3.0/requirements.txt` ghim cứng `onnx==1.8.1`, `onnxruntime==1.8.0`, `onnx-simplifier==0.3.5` cùng `pycocotools>=2.0.2`, `tensorboard`, `scikit-image`, `ninja`. Các bản `onnx/onnxruntime` năm 2021 không có wheel cho Python 3.12 / NumPy 2.x và không hỗ trợ CUDA 12.6.
   - *Cách xử lý:* **Không chạy `pip install -e .` hay `pip install -r requirements.txt`**. Dùng `PYTHONPATH=data/yolox/YOLOX-0.3.0` (hoặc `sys.path.insert`) và chỉ cài đúng các gói phục vụ inference + ONNX mới.

2. **Lỗi chuỗi import thừa `yolox.data.__init__` kéo theo `pycocotools` và `tqdm`:**
   - *Hiện tượng:* Khi chạy `tools/demo.py` hoặc `from yolox.data.data_augment import ValTransform`, `yolox/data/__init__.py` tự động `from .datasets import *` → `coco.py` ném `ModuleNotFoundError: No module named 'pycocotools'`. Sau khi stub `pycocotools`, `voc.py` lại kéo `evaluators/coco_evaluator.py` ném tiếp `ModuleNotFoundError: No module named 'tqdm'`. (Nếu stub giả `tqdm` bằng `types.ModuleType` không có `__spec__`, `torch._dynamo.trace_rules` còn ném `ValueError: tqdm.__spec__ is None` khi `import torchvision`).
   - *Cách xử lý:* Cài `tqdm` thật (`pure-Python`) và stub `pycocotools` (`coco`, `cocoeval`) trong script inference [bench_yolox.py](bench_yolox.py) thay vì phải build extension Cython `pycocotools` không cần thiết cho inference.

3. **Lỗi `onnxruntime-gpu==1.32.0` (bản mới nhất trên PyPI) thiếu `cublasLt64_13.dll`:**
   - *Hiện tượng:* Cài `onnxruntime-gpu` không ghim phiên bản sẽ kéo bản `1.32.0` build cho **CUDA 13.x**, khi chạy `InferenceSession` báo `Error loading onnxruntime_providers_cuda.dll which depends on cublasLt64_13.dll which is missing (Error 126)` và tự rơi về `CPUExecutionProvider`.
   - *Cách xử lý:* Hạ phiên bản tương thích CUDA 12: `uv pip install --python .\.venv\Scripts\python.exe "onnxruntime-gpu<1.24"` (ra bản **`1.23.2`**), đồng thời thêm thư mục `torch/lib` vào `PATH` và `os.add_dll_directory()` trước khi `import onnxruntime` để dùng chung `cublas64_12.dll` / `cudnn64_9.dll` từ PyTorch.

4. **Lỗi `torch.onnx.export(..., dynamo=True)` với `batch=1` khi đặt `dynamic_shapes`:**
   - *Hiện tượng:* Ở PyTorch `2.14.1`, `torch.export` mặc định chuyên biệt hóa kích thước `1` (0/1 specialization), ném `ConstraintViolationError: batch <= 64 satisfy the generated guard <= 2` / `Invalid ranges [2:1]`.
   - *Cách xử lý:* Truyền `dummy_export` có `batch = 2` (`dummy.repeat(2, 1, 1, 1)`) khi gọi `torch.onnx.export(..., dynamo=True, dynamic_shapes={"x": {0: torch.export.Dim("batch", min=1, max=64)}})`.

### Lệnh tái lập từ đầu

```powershell
# 1. Tải YOLOX 0.3.0 và weights yolox_tiny.pth (0.1.1rc0) vào data/yolox/
.\.venv\Scripts\python.exe -c "
import pathlib, tarfile, urllib.request
d = pathlib.Path('data/yolox'); d.mkdir(parents=True, exist_ok=True)
urllib.request.urlretrieve('https://github.com/Megvii-BaseDetection/YOLOX/archive/refs/tags/0.3.0.tar.gz', d / 'yolox_0.3.0.tar.gz')
with tarfile.open(d / 'yolox_0.3.0.tar.gz') as tf: tf.extractall(d)
urllib.request.urlretrieve('https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_tiny.pth', d / 'yolox_tiny.pth')
"

# 2. Cài tối thiểu dependency inference + ONNX Runtime GPU tương thích CUDA 12
uv pip install --python .\.venv\Scripts\python.exe tabulate loguru thop tqdm opencv-python-headless onnx onnxscript "onnxruntime-gpu<1.24"

# 3. Chạy benchmark PyTorch + export ONNX + kiểm tra ONNX Runtime GPU
.\.venv\Scripts\python.exe submission/yolox/bench_yolox.py
```

---

## 2. Baseline & Tối ưu Inference PyTorch — Phân tích nút thắt (+2)

Đo theo phương pháp tương tự `lab/s1/bench.py` (`10` lượt warmup + `50` lượt đo `gpu_fwd` với `torch.cuda.synchronize()`, lấy `median` và `p95`, kèm phân tách `30` lượt end-to-end gồm `cpu_preproc` bằng `ValTransform`, `H2D`, `gpu_fwd` và `cpu_nms` bằng `yolox.utils.postprocess`, kích thước đầu vào `416×416`).

| Tag cấu hình | Batch | Precision / Layout | GPU Fwd Median (`ms`) | GPU Fwd (`img/s`) | CPU Preproc (`ms`) | H2D (`ms`) | CPU NMS (`ms`) | E2E Median (`ms`) | E2E (`img/s`) |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| `baseline_b1_fp32` | 1 | `fp32` · `NCHW` | 9.48 | 105.5 | 1.40 | 0.36 | 0.87 | 12.52 | 79.9 |
| `b1_fp16_cl` | 1 | `fp16` · `channels_last` | 11.57 | 86.4 | 1.38 | 0.40 | 0.87 | 14.88 | 67.2 |
| `b16_fp32` | 16 | `fp32` · `NCHW` | 36.13 | 442.8 | 21.37 | 4.09 | 8.27 | 70.09 | 228.3 |
| `b16_fp16` | 16 | `fp16` · `NCHW` | 22.90 | 698.8 | 21.55 | 4.20 | 8.46 | 57.28 | 279.3 |
| `b16_fp16_cl` | 16 | `fp16` · `channels_last` | **21.20** | **754.8** | 21.81 | 4.43 | 8.43 | **55.88** | **286.4** |

- **Vị trí nút thắt thực tế:**
  1. Ở `baseline_b1_fp32`, chỉ riêng phần gọi kernel PyTorch cho 1 ảnh mất `9.48 ms` (bị chi phối bởi Python dispatch & launch nhiều lớp Conv nhỏ của backbone CSPDarknet + FPN + Head khi `batch=1`). Thậm chí bật `fp16 + channels_last` ở **`batch=1`** lại chậm đi (`9.48 → 11.57 ms`) vì kích thước tensor quá nhỏ chưa lấp đầy Tensor Core, trong khi chi phí cast `autocast` và chuyển đổi layout `NHWC` trên từng ảnh lại tăng thêm.
  2. Khi tăng **`batch=16`**, thông lượng GPU thuần (`gpu_fwd_img_s`) nhảy vọt từ `105.5 → 442.8 img/s` (`fp32`, **`4.20×`**), tiếp tục lên `698.8 img/s` với **`fp16`** (`+57.8%`), và đạt **`754.8 img/s`** khi kết hợp **`fp16 + channels_last`** (gấp **`7.15×`** baseline về GPU forward!).
  3. **Tuy nhiên nút thắt lớn nhất ở pipeline End-to-End lại nằm trên CPU:** Ở cấu hình tối ưu `b16_fp16_cl`, GPU forward chỉ mất **`21.20 ms`** (chiếm `37.9%` chu kỳ), còn lại **`34.66 ms` (`62.0%`)** bị kẹt ở **`cpu_preproc` (`21.81 ms` — OpenCV resize + pad letterbox từng ảnh trên 1 luồng CPU)**, **`cpu_nms` (`8.43 ms` — `torchvision.ops.nms` sau khi D2H)** và `H2D` (`4.43 ms`). Vì CPU preproc và NMS tăng tuyến tính theo batch nên thông lượng E2E chỉ tăng từ `79.9 → 286.4 img/s` (`3.58×`), thấp hơn một nửa tốc độ GPU (`754.8 img/s`). Hướng tối ưu tiếp theo ngoài phạm vi benchmark model là đẩy resize/pad/normalize sang GPU (giống `gpu_preproc` ở S1) hoặc chạy đa luồng CPU tiền xử lý song song với GPU.

---

## 3. Export ONNX & Chạy trên ONNX Runtime GPU (`CUDAExecutionProvider`) (+2)

- **File ONNX đã export:** `data/yolox/yolox_tiny.onnx` (`0.75 MB` graph + `20.2 MB` `yolox_tiny.onnx.data` external weights, opset 18, dynamic batch).
- **Provider thực thi:** `['CUDAExecutionProvider', 'CPUExecutionProvider']` trên `onnxruntime-gpu==1.23.2`.

### Bảng so sánh tốc độ & độ lệch output so với PyTorch `fp32`

| Runtime | Batch | Median (`ms`) | p95 (`ms`) | Throughput (`img/s`) | So với PyTorch cùng batch |
|---|---:|---:|---:|---:|---|
| PyTorch `fp32` (GPU fwd only) | 1 | 9.48 | 15.66 | 105.5 | 1.00× |
| **ONNX Runtime GPU** (bao gồm H2D+D2H) | **1** | **6.41** | **10.14** | **156.1** | **Nhanh hơn 1.48×** (dù tính cả copy H2D/D2H) |
| PyTorch `fp32` (GPU fwd only) | 16 | 36.13 | 36.84 | 442.8 | 1.00× |
| PyTorch `fp16 + channels_last` (GPU fwd) | 16 | 21.20 | 21.96 | 754.8 | `fp16` Tensor Core |
| **ONNX Runtime GPU (`fp32`)** (H2D+D2H) | **16** | **40.09** | **42.44** | **399.1** | `~36 ms` compute + `~4 ms` H2D/D2H |

*(Lưu ý: ở `batch=1`, ONNX Runtime cắt bỏ toàn bộ chi phí dispatch Python từng lớp của ResNet/YOLOX head nên hạ độ trễ từ `9.48 ms` xuống `6.41 ms` (`1.48×`); còn ở `batch=16`, ORT đang chạy graph `fp32` kèm cả H2D/D2H `~4 ms` cho 16 ảnh `416×416×3` nên tổng `40.09 ms` tương đương `36.13 ms` compute + `4.09 ms` H2D của `b16_fp32`.)*

### Kiểm tra độ lệch output (PyTorch `fp32` vs ONNX Runtime GPU trên `dog.jpg`)
- **Sau `postprocess` (`conf=0.25, nms=0.45`):**
  - Số object phát hiện: **`3` detections** ở cả PyTorch và ONNX Runtime (`100%` khớp số lượng và nhãn lớp).
  - Độ lệch lớn nhất trên toàn bộ tensor `[x1, y1, x2, y2, obj_conf, cls_conf, cls_id]`: **`postprocess_max_abs_diff = 0.0135`** (trên tọa độ ảnh `416×416`, sai số tương đối ~`0.003%`).
- **Trên raw output `[1, 3549, 85]` trước NMS:**
  - `obj_cls_max_abs_diff = 0.00999`
  - `raw_mean_abs_diff = 0.00186`
  - `raw_max_abs_diff = 3.1157` (chỉ xuất hiện ở một số anchor nền có điểm số cực nhỏ bị loại bỏ bởi NMS, nơi sai số dấu phẩy động `1e-5` bị khuếch đại qua hàm `exp(w) * stride` khi giải mã kích thước hộp bao).
