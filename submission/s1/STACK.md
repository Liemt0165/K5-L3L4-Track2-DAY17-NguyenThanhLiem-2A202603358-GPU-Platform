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
