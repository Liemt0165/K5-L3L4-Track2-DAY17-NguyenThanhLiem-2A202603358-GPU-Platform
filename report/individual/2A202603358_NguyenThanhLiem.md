# Báo cáo cá nhân · Lab 17

## 1. Thông tin học viên

- **Họ và tên:** Nguyen Thanh Liem
- **MSSV:** 2A202603358
- **Lớp:** K5 · L3/L4 · Track 2
- **Email:** liemt0165@gmail.com
- **Link repo bài nộp:** https://github.com/Liemt0165/K5-L3L4-Track2-DAY17-NguyenThanhLiem-2A202603358-GPU-Platform
- **Ngày học Day17 theo lịch lớp:** 2026-12-01
- **Môi trường S1 và laptop S2:** Windows 11 (`AMD64`, `16` logical CPUs), Python `3.12.2`, GPU `NVIDIA GeForce RTX 3060` (`12288 MiB`, `sm_86`), Driver `610.88`, CUDA `12.6`, cuDNN `91002`, PyTorch `2.14.1+cu126` ([env.json](../../results/env.json), [local.json](../../results/local.json)).
- **Nguồn S1:** Số đo thực tế trực tiếp trên **GPU NVIDIA GeForce RTX 3060 local** (không dùng fixture dự phòng), thực hiện qua đầy đủ các commit từ `e07aeab` đến `e43ece4`.

---

## 2. Tóm tắt cách làm

Bài thực hành đi tuần tự qua 3 chặng từ tối ưu đơn GPU đến điều phối cụm worker và thiết kế hệ thống quy mô `100×`:
1. **CP1 & S1 (Đơn GPU — `lab/s1/pipeline.py`):** Khai báo MSSV trong [student.txt](../../submission/student.txt), kiểm tra stack GPU ([STACK.md](../../submission/s1/STACK.md)), đo baseline bằng profiler trước khi sửa. Từ trace/summary chỉ ra nghẽn do batch nhỏ (`16`) và resize PIL từng ảnh trên CPU, thực hiện tuần tự từng thay đổi một (`batch64` → thử nghiệm thất bại `workers4` → `gpu_preproc` → `amp` → `channels_last`), đưa thông lượng suy luận từ `3,015` lên **`19,079 img/s` (`6.33×`)** và train từ `1,274` lên **`4,036 img/s` (`3.17×` ở `amp`)**.
2. **CP3–CP4 & S2 (Cụm worker trên CPU — `lab/s2/`):** Lưu và commit dự đoán trước khi đo ([predictions.yaml](../../submission/s2/predictions.yaml), commit `30215a2`). Sửa lỗi `spawn` trên Windows trong [demo_spawn.py](../../lab/s2/demo_spawn.py) và [executors.py](../../lab/s2/executors.py), đo ma trận `3×4` và đường scaling `w1` (`1..8` processes) để fit hệ số tuần tự Amdahl `s ≈ 0.13–0.21`. Khắc phục hai lỗi chia shard trong [shard.py](../../lab/s2/shard.py) (đưa `imbalance` từ `1.38×` về **`1.02×`**, `0` trùng/mất) và cài đặt `policy_queue` trong [policy.py](../../lab/s2/policy.py) giảm tổng chi phí mô phỏng từ `21,865.8` xuống **`390.0`** (`p95_wait_s = 0 s`).
3. **CP5 & S3 (Thiết kế scale 100× — `submission/s3/`):** Áp dụng trực tiếp thông số đo S1/S2 để thiết kế hệ thống **LogiX-VN Parcel Vision 100×** (`5,000 req/s` = `20,000 img/s`, `SLO p95 = 100 ms`), tính toán sizing 3 tầng, headroom cold-start, chọn GPU `dedicated` + Kueue và viết 3 file manifest Kubernetes.

- **Trạng thái checkpoint:** Hoàn thành đầy đủ **CP1–CP5** (`14/14` mục trên `run.py status`, `22/22` kiểm tra nhất quán S3, `67/67` điểm tự kiểm script D) và **đã hoàn thành toàn bộ 4 hạng mục Bonus** (tối đa `+10` điểm theo `RUBRIC.md`: YOLOX setup/tối ưu/ONNX `+6`, `gloo` all-reduce `+2`, Python `3.14t` free-threaded `+1`, Verification ladder GPU local `+1`).
- **Giới hạn bằng chứng:** S1 đo trên GPU RTX 3060 chạy PyTorch trên Windows 11 (khác Linux ở chi phí `spawn` với `DataLoader` và ảnh hưởng lên `channels_last` khi train); thiết kế S3 dùng số đo benchmark chuẩn hóa ở S1/S2 và giá GPU thị trường ước tính chứ chưa triển khai lên cụm Kubernetes thật.

---

## 3. Kết quả và bằng chứng

### S1 — GPU
- **Tài liệu & kết quả tổng hợp:** [STACK.md](../../submission/s1/STACK.md), [OPTIMISE.md](../../submission/s1/OPTIMISE.md), [results/s1.json](../../results/s1.json).
- **Code đã sửa:** [lab/s1/pipeline.py](../../lab/s1/pipeline.py).
- **Các lượt đo theo thứ tự commit & raw JSON:**
  - `baseline` (commit `e07aeab`): [bench_baseline.json](../../results/s1/bench_baseline.json), [profile_baseline_summary.json](../../results/s1/profile_baseline_summary.json) — Train `1,273.8 img/s` (`loss = 1.814`), Infer `3,015.0 img/s`, `p95 = 4.17 ms`, `cold = 0.105 s`.
  - `batch64` (commit `4b7ffae`): [bench_batch64.json](../../results/s1/bench_batch64.json), [profile_batch64_summary.json](../../results/s1/profile_batch64_summary.json) — Train `2,498.1 img/s`, Infer `4,666.2 img/s`, `waiting for data = 12.75 ms`.
  - `workers4` (commit `78b79fa`, *thay đổi không giúp ích*): [bench_workers4.json](../../results/s1/bench_workers4.json), [profile_workers4_summary.json](../../results/s1/profile_workers4_summary.json) — Train tụt còn `629.3 img/s`, Infer tụt còn **`156.1 img/s`**, `cold` tăng lên **`12.117 s`**. Dù ở steady-state `data_wait_ms` giảm còn `0.25 ms`, chi phí `spawn` 4 tiến trình mới trên Windows lặp lại ở mỗi `iter(loader)` lớn hơn nhiều lần thời gian một epoch ngắn.
  - `gpu_preproc` (commit `951af06`): [bench_gpu_preproc.json](../../results/s1/bench_gpu_preproc.json) — Train `3,677.9 img/s`, Infer `12,383.0 img/s` (`agreement = 0.9990`).
  - `amp` (commit `7f21235`): [bench_amp.json](../../results/s1/bench_amp.json) — Train đạt đỉnh **`4,035.9 img/s`** (`3.17×` baseline, `loss = 1.595`), Infer `15,381.4 img/s` (`agreement = 0.9985`).
  - `channels_last` (commit `e43ece4`, **đã export ra `results/s1.json`**): [bench_channels_last.json](../../results/s1/bench_channels_last.json) — Infer đạt đỉnh **`19,079.0 img/s`** (`6.33×` baseline), `p50 = 2.58 ms`, `p95 = 3.20 ms`, `cold = 0.132 s`, `agreement = 0.9965` (≥ 0.98). Train giảm về `1,858.1 img/s` (đã giải thích chi tiết trong [OPTIMISE.md](../../submission/s1/OPTIMISE.md)).

### S2 — Cụm worker
- **Dự đoán trước đo:** [predictions.yaml](../../submission/s2/predictions.yaml) — lưu và commit trước matrix tại commit **`30215a2`** (`predictions_mtime <= matrix.time`, `n_workers = 8`).
- **Phân tích & kết quả export:** [FINDINGS.md](../../submission/s2/FINDINGS.md), [results/s2.json](../../results/s2.json).
- **Bằng chứng từng bậc:**
  - **Spawn & Executors (commit `fb76396`):** [demo_spawn.py](../../lab/s2/demo_spawn.py), [executors.py](../../lab/s2/executors.py).
  - **Matrix 12/12 ô:** [matrix.json](../../results/s2/matrix.json) (`w1/processes = 3.00×`, `w2/threads = 6.29×`, `w3/threads = 7.33×`, `w3/async = 7.01×`).
  - **Đường scaling W1 & Amdahl:** [scale_w1_processes.json](../../results/s2/scale_w1_processes.json) — tốc độ tại `n = 1, 2, 4, 8` lần lượt là `1.00×`, `1.74×`, `2.88×`, `3.22×` (`efficiency` giảm từ `87% → 72% → 40.2%`); hệ số tuần tự `s` nằm trong khoảng **`0.130–0.213`** (~`0.173` toàn dải) phản ánh chi phí cố định `spawn` + `pickle` trên Windows.
  - **Chia dữ liệu (commit `a59237e`):** [shard.py](../../lab/s2/shard.py), [shard.json](../../results/s2/shard.json) — xử lý đúng `6,000/6,000` kiện, `0` trùng, `0` mất, `imbalance = 1.02×` (≤ 1.25).
  - **So sánh Autoscaler (commit `2ef6a2f`):** [policy.py](../../lab/s2/policy.py), [autoscale_cpu_sim.json](../../results/s2/autoscale_cpu_sim.json), [autoscale_queue_sim.json](../../results/s2/autoscale_queue_sim.json) — trên `seed = 1435, T_cold = 0.132 s`, `policy_cpu` giữ nguyên `1` worker (`scale_changes = 0`) vì CPU chỉ đạt `15%`, gây `p95_wait_s = 133 s`, vi phạm SLO `91.6%`, `cost = 21,865.8`; `policy_queue` điều chỉnh `6` lần dựa trên backlog và `starting` workers, đạt `p95_wait_s = 0 s`, vi phạm `0.0%`, `cost = 390.0` (đạt tỷ số `×0.55` đến `×0.95` so với policy tham chiếu trên 6 seed công khai).

### S3 — Thiết kế scale
- **Ứng dụng được chọn:** **LogiX-VN Parcel Vision 100×** — phân loại ảnh kiện hàng thời gian thực cho 100 trạm chia hàng (4 góc camera/kiện, dùng lại ResNet-18 tối ưu từ S1).
- **Tài liệu & cấu hình:** [design.yaml](../../submission/s3/design.yaml), [DESIGN.md](../../submission/s3/DESIGN.md) (trả lời đầy đủ 8 câu hỏi theo mục 1–8).
- **Manifests (`submission/s3/manifests/`):**
  - [01-gpu-inference-deployment.yaml](../../submission/s3/manifests/01-gpu-inference-deployment.yaml) (`Deployment`, `nvidia.com/gpu: 1`, `readinessProbe` `/ready`)
  - [02-gpu-inference-service.yaml](../../submission/s3/manifests/02-gpu-inference-service.yaml) (`Service` `ClusterIP` ports `8000`, `8080`)
  - [03-gpu-inference-hpa.yaml](../../submission/s3/manifests/03-gpu-inference-hpa.yaml) (`HPA v2` theo `logix_inference_queue_depth`, `min: 2`, `max: 3`)
- **Bonus (tối đa +10 điểm trong `RUBRIC.md`, đã thực hiện đủ bằng chứng):**
  1. **YOLOX-tiny (`+2 / +2 / +2 = +6`):** [SETUP-yolox.md](../../submission/yolox/SETUP-yolox.md), [bench_yolox.py](../../submission/yolox/bench_yolox.py), [bench_yolox.json](../../results/yolox/bench_yolox.json). Dựng chạy thành công YOLOX `0.3.0` (`yolox_tiny.pth`) trên `Python 3.12.2 + PyTorch 2.14.1+cu126` (xử lý lỗi `requirements.txt`, chuỗi import `pycocotools`/`tqdm`, ghim `onnxruntime-gpu<1.24` cho CUDA 12 và `torch.export` `batch=2`); tối ưu inference tăng GPU forward `105.5 → 754.8 img/s` (`7.15×`, chỉ rõ nút thắt `62.0%` nằm ở CPU preproc + NMS); export ONNX và chạy trên `CUDAExecutionProvider` đạt `6.41 ms` (`156.1 img/s` ở `b1`) và `40.09 ms` (`399.1 img/s` ở `b16`), sai lệch sau NMS `0.0135` (`3/3` detections khớp).
  2. **`torch.distributed` (`gloo`, CPU) All-Reduce vs Ring (`+2`):** [allreduce_gloo.py](../../submission/s2/allreduce_gloo.py), [bonus_allreduce.json](../../results/s2/bonus_allreduce.json) và mục 6.1 trong [FINDINGS.md](../../submission/s2/FINDINGS.md) — đo `N ∈ {2, 3, 4}` trên `S ∈ {4..128 MB}`, đối chiếu $2(N-1)/N \cdot S / B$ ($B \approx 468.3\text{ MB/s}$).
  3. **Python `3.14t` Free-Threaded so với Python `3.12` (`+1`):** [w1_314t.py](../../submission/s2/w1_314t.py), [bonus_w1_py312.json](../../results/s2/bonus_w1_py312.json), [bonus_w1_py314t.json](../../results/s2/bonus_w1_py314t.json) và mục 6.2 trong [FINDINGS.md](../../submission/s2/FINDINGS.md) — `threads(8)` trên W1 tăng từ `1.05×` (`2.468 s`) lên **`5.63×`** (`0.298 s`) nhờ tắt GIL (`--disable-gil`).
  4. **Verification Ladder trên GPU local (`+1`):** Mục 4 trong [STACK.md](../../submission/s1/STACK.md) — kiểm chứng 5 tầng từ `nvidia-smi` (Driver `610.88`, RTX 3060) → bundled CUDA `12.6` → `torch.cuda` → FP16 matmul kernel (`1.728 ms`) → `run.py check env`.

---

## 4. Quyết định kỹ thuật

1. **Đẩy tiền xử lý lên GPU (`uint8` 32×32 → `F.interpolate` CUDA) thay vì tăng `NUM_WORKERS` (`951af06` vs `78b79fa`):**
   Khi `batch64` lộ nút thắt `waiting for data = 12.75 ms`, phương án thông thường là tăng `NUM_WORKERS = 4`, nhưng trên Windows (`spawn`) việc đó làm `cold` tăng lên `12.1 s` và kéo tốc độ infer rớt `30×` (`4,666 → 156 img/s`). Chuyển tiền xử lý sang GPU với `NUM_WORKERS = 0` vừa giải quyết triệt để CPU bottleneck vừa giảm `16×` băng thông PCIe, nâng infer lên `12,383 img/s`.
2. **Export `channels_last` (`results/s1.json`, `e43ece4`) dù train ở lượt này chậm hơn `amp` (`7f21235`):**
   Hệ thống phục vụ thời gian thực (S2/S3) phụ thuộc vào thông lượng và độ trễ **inference**. Ở inference (`no_grad`), `channels_last` + `fp16` giúp bỏ qua overhead chuyển layout nội bộ của cuDNN (`nchwToNhwcKernel`), nâng `X_gpu_img_s` từ `15,381` lên `19,079 img/s` (`p95 = 3.20 ms`). Trong sản xuất, cấu hình training và serving được tách riêng để train giữ `amp` (`4,036 img/s`) còn serving dùng `amp + channels_last`.
3. **Tính `current = obs.ready + obs.starting` và chống scale-down sớm trong `policy_queue` (`2ef6a2f`):**
   Khi `T_cold` kéo dài (`10–40 s` trên seed chấm ẩn), các worker mới gọi chưa làm giảm `waiting` ngay. Việc cộng cả `starting` vào năng lực sắp sẵn sàng ngăn lỗi scale-out vống, giúp giữ chi phí thấp hơn `0.55×–0.95×` policy tham chiếu.
4. **Con số sẵn sàng bảo vệ trong vấn đáp:**
   - **Con số:** `replicas_peak = 3` và `per_replica_rps = 3,500 req/s` cho tầng `gpu-inference` trong [design.yaml](../../submission/s3/design.yaml).
   - **Nguồn & đơn vị:** Đo trực tiếp từ `X_gpu_img_s = 19,078.98 img/s` trong [results/s1.json](../../results/s1.json). Do mỗi kiện hàng (1 request) chụp **4 góc camera** (`4 img/req`), công suất thô 1 GPU RTX 3060 là `19,079 / 4 ≈ 4,770 req/s`; trừ hao ~26.6% chi phí đóng gói tensor/gRPC ở tải thực tế, lấy mức an toàn `X = 3,500 req/s` (`14,000 img/s`). Với `peak_rps = 5,000 req/s` và hệ số sử dụng mục tiêu `ρ = 0.70`, công thức cho $\lceil 5,000 / (3,500 \times 0.70) \rceil = \lceil 2.04 \rceil = \mathbf{3}$ GPU.
   - **Độ nhạy khi đầu vào thay đổi:** Nếu một kiện hàng tăng từ 4 góc lên **6 góc camera** (`30,000 img/s` ở đỉnh), công suất mỗi GPU giảm xuống `3,500 × 4 / 6 ≈ 2,333 req/s` → số GPU peak phải tăng từ `3` lên $\lceil 5,000 / (2,333 \times 0.7) \rceil = \mathbf{4}$ GPU. Nếu chấp nhận nâng `ρ` lên `0.85` (đánh đổi headroom khi pod mới cold start), `3,500 × 0.85 = 2,975 req/s` → chỉ cần $\lceil 5,000 / 2,975 \rceil = \mathbf{2}$ GPU peak (tiết kiệm 1 GPU nhưng rủi ro rớt SLO nếu 1 GPU bị sự cố hoặc có burst đột ngột).

---

## 5. Khó khăn và cách xử lý

- **S1 — `NUM_WORKERS = 4` làm chậm kỷ lục trên Windows:** Ban đầu khi thấy `waiting for data = 12.75 ms`, việc bật 4 worker khiến infer mất tới `12.1 s` cold start và rớt xuống `156 img/s`. Đọc cấu trúc `run_infer` trong `lab/s1/bench.py` (gọi lại `iter(loader)` qua nhiều pass) và `profile_workers4_summary.json` (`0.25 ms` steady-state) giúp nhận ra nguyên nhân là `spawn` trên Windows thay vì lỗi phần cứng, từ đó chuyển hướng sang `gpu_preproc`.
- **S1 — `channels_last` giảm tốc độ train trên ảnh `64×64`:** Trên RTX 3060 Windows, việc chuyển layout `channels_last` mỗi step trong pha train kết hợp SGD backward làm tốc độ train giảm từ `4,036` xuống `1,858 img/s`, ngược với infer tăng lên `19,079 img/s`. Em giữ lại số đo thực tế và phân tích rõ nguyên nhân bất đối xứng giữa pha train và inference trong `OPTIMISE.md`.
- **S2 — Đụng độ `spawn` và `hash()` trên đa tiến trình:** Lỗi `RuntimeError` ở `demo_spawn.py` và `PicklingError` với `lambda` ở `executors.py` xuất hiện ngay khi chạy trên Windows; sửa bằng chốt `if __name__ == "__main__":` và hàm top-level `_apply`. Với bài toán `shard`, kiểm tra phân bố theo mã kho cho thấy `HCM` chiếm 45% dẫn tới `imbalance = 1.38×`, đồng thời `hash()` khác nhau giữa các worker `spawn` gây mất/trùng kiện; sửa bằng `blake2b` trên toàn bộ `parcel_id`.

---

## 6. Tự đánh giá

- **Đối chiếu CP1–CP5 và Rubric:**
  - `python run.py status`: **`14/14`** hạng mục đạt (đầy đủ `env.json`, `local.json`, S1 baseline/profile/≥3 runs/export/tài liệu, S2 predictions trước matrix/matrix/shard/policy/export, S3 `design.yaml` + `DESIGN.md`).
  - `python run.py s3 check`: **`22/22`** kiểm tra nhất quán đạt.
  - `python run.py grade`: **`67/67`** điểm ước tính phần script (D) — lưu ý: ngưỡng GPU trong `grader/thresholds.py` hiện vẫn ở trạng thái tạm thời (`GPU_THRESHOLDS_CALIBRATED = False`), và **33 điểm TA chấm (J)** + vấn đáp 2 phút + tối đa **+10 điểm Bonus** chưa được TA chấm cho đến khi nộp bài. Không có file nào trong `FROZEN.sha256` bị thay đổi.
- **Công cụ AI đã dùng & kiểm chứng:** Em có sử dụng trợ lý AI để hỗ trợ tổng hợp số liệu từ các file `results/*.json`, trình bày bảng biểu và rà soát tính khớp nối giữa `design.yaml` với `DESIGN.md` và báo cáo cá nhân; toàn bộ số liệu gốc đều do em trực tiếp chạy đo trên máy cá nhân qua các commit lịch sử và đã tự kiểm chứng lại bằng `run.py status`, `run.py s3 check` và `run.py grade`.

---

## 7. Tài liệu tham khảo

- Tài liệu hướng dẫn ngay trong repository: [docs/s1-gpu.md](../../docs/s1-gpu.md), [docs/s2-cluster.md](../../docs/s2-cluster.md), [docs/s3-design.md](../../docs/s3-design.md), [RUBRIC.md](../../RUBRIC.md).
- PyTorch Documentation — Automatic Mixed Precision (`torch.amp`) & Memory Formats (`torch.channels_last`): https://pytorch.org/docs/stable/amp.html
- Python Standard Library — `multiprocessing` (`spawn` context), `asyncio` (`Semaphore`, `gather`), `hashlib.blake2b`: https://docs.python.org/3/library/
- Kubernetes Documentation — HorizontalPodAutoscaler (`autoscaling/v2`) & Probes: https://kubernetes.io/docs/tasks/run-application/horizontal-pod-autoscale/
