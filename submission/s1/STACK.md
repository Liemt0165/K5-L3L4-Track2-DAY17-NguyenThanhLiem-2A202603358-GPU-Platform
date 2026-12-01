# S1 · GPU Stack (2A202603358)

## 1. Thông số môi trường thực tế (`results/env.json`)

| Thành phần | Giá trị đo được |
|---|---|
| Hệ điều hành / Kiến trúc | Windows 11 (`AMD64`, `16` logical CPUs) |
| Python | `3.12.2` |
| GPU (Phần cứng) | `NVIDIA GeForce RTX 3060` (`12288 MiB`) |
| Compute Capability | `[8, 6]` (`sm_86`, kiến trúc Ampere) |
| NVIDIA Driver | `610.88` |
| CUDA Runtime (PyTorch) | `12.6` |
| cuDNN | `91002` |
| PyTorch | `2.14.1+cu126` |

## 2. Chuỗi từ phần cứng đến framework của máy bạn

```text
[Framework]      PyTorch 2.14.1+cu126 (Python 3.12.2)
                       │  gọi thư viện kernel & runtime CUDA
[CUDA Libraries] CUDA Runtime 12.6 + cuDNN 91002 (conv, matmul, tensor ops)
                       │  giao tiếp qua CUDA Driver API
[Driver / OS]    NVIDIA Driver 610.88 trên Windows 11 (quản lý bộ nhớ, nạp kernel lên GPU)
                       │  PCIe
[Hardware]       NVIDIA GeForce RTX 3060 · 12288 MiB VRAM · Compute Capability 8.6 (sm_86)
```

## 3. Trả lời hai câu hỏi

### Câu 1: Một wheel PyTorch build cho CUDA mới hơn mức driver hỗ trợ sẽ báo lỗi gì, và lỗi đó nằm ở tầng nào?

- **Tầng xảy ra lỗi:** Tầng **NVIDIA Driver / CUDA Driver API** khi CUDA Runtime của PyTorch cố khởi tạo GPU (`torch.cuda.is_available()` trả `False` hoặc ném `RuntimeError` khi gọi `.to("cuda")`).
- **Thông báo lỗi điển hình:** `CUDA driver version is insufficient for CUDA runtime version` (hoặc `Error 35: CUDA driver version is insufficient...` / `Found no NVIDIA driver...` tùy phiên bản PyTorch).
- **Lý do:** PyTorch đi kèm CUDA Runtime (`libcudart`), nhưng mọi lời gọi thực thi GPU đều phải đi qua NVIDIA Driver trên hệ điều hành (`libcuda` / `nvcuda.dll`). Driver chỉ hỗ trợ ngược tới một phiên bản CUDA tối đa nhất định (minor/major compatibility); nếu CUDA Runtime mới hơn giới hạn của driver (và không có forward-compatibility package phù hợp), driver sẽ từ chối khởi tạo.

### Câu 2: Một image chỉ build cho `sm_90` chạy trên GPU của bạn (`sm_86`) sẽ ra sao?

- `sm_90` là kiến trúc Hopper (ví dụ H100), mới hơn `sm_86` (Ampere — RTX 3060 của máy này).
- Nếu image chỉ biên dịch sẵn mã máy (`SASS` / `cubin`) riêng cho `sm_90` mà **không kèm mã trung gian PTX** tương thích ngược, khi chạy kernel trên RTX 3060 (`sm_86`) GPU sẽ không đọc được binary đó và ném lỗi `CUDA error: no kernel image is available for execution on the device` (PyTorch cũng có thể cảnh báo ngay lúc import/init về compute capability không khớp).
- Để chạy được trên `sm_86`, image phải được build có bao gồm `sm_86` hoặc có PTX để driver JIT-compile xuống `sm_86` (tuy nhiên các tính năng phần cứng riêng của Hopper như TMA/FP8 đặc thù vẫn không dùng được trên Ampere).

## 4. Bonus · Verification Ladder trên GPU Local (Windows 11 + RTX 3060)

Quy trình kiểm chứng từng tầng từ dưới lên trên sau khi tự cài đặt Driver NVIDIA và PyTorch CUDA trong môi trường `.venv` (`uv`):

| Tầng | Lệnh kiểm tra | Kết quả quan sát thực tế | Ý nghĩa xác nhận |
|---|---|---|---|
| **1. Hardware & Driver** | `nvidia-smi` | `NVIDIA GeForce RTX 3060`, `12288 MiB`, Driver `610.88`, CUDA UMD `13.3` | OS nhận đúng GPU qua PCIe và driver WDDM hoạt động |
| **2. CUDA Runtime** | `where.exe nvcc` & `torch.version.cuda` | Không cài CUDA Toolkit ngoài (`nvcc not on PATH`); PyTorch đóng gói `CUDA 12.6` + `cuDNN 91002` | Wheel `torch==2.14.1+cu126` tự mang `libcudart`/`cublas`/`cudnn` khớp với Driver `610.88` |
| **3. Framework Probe** | `python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_capability(0))"` | `True (8, 6)` (`sm_86`, `NVIDIA GeForce RTX 3060`) | PyTorch khởi tạo được CUDA Driver API và nhận đúng kiến trúc Ampere |
| **4. Kernel Execution** | Nhân ma trận `2048×2048` FP16 trên CUDA + `torch.cuda.synchronize()` | `fp16 matmul 2048x2048: 1.728 ms` (Tensor Core) | Thực thi kernel cuBLAS trên GPU thành công, không treo hay lỗi `no kernel image` |
| **5. Lab Contract** | `python run.py check env` | Sinh `results/env.json` hợp lệ | Sẵn sàng đo toàn bộ S1 trên GPU thật |

