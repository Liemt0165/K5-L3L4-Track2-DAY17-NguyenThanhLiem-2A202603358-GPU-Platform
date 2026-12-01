# LogiX-VN Parcel Vision 100× — Thiết kế Scale (2A202603358)

Tài liệu thiết kế này trình bày giải pháp mở rộng hệ thống phân loại ảnh kiện hàng **LogiX-VN Parcel Vision** từ quy mô 1 trạm phân loại (1 máy cục bộ) lên phục vụ **100 trạm phân loại đồng thời (`100×`)**, đồng bộ thông số với [design.yaml](design.yaml) và bộ manifest trong [manifests/](manifests/).

---

## 1. Ứng dụng và tải (`app` & `load`)

- **Đối tượng dùng & luồng đi của 1 request:** Camera công nghiệp tại **100 trạm chia hàng** của LogiX-VN chụp đồng thời **4 góc ảnh/kiện hàng** (`32×32` crop JPEG/RGB) gửi qua mạng nội bộ tới dịch vụ phân loại nhãn/loại kiện để điều khiển tay gạt (diverter gate) phân làn băng chuyền theo thời gian thực.
  - Luồng request: `Camera trạm (4 ảnh/kiện) → ingest-gateway (TLS, xác thực trạm, kiểm tra payload) → preprocess-batcher (consistent hashing theo parcel_id, giải mã JPEG, gom micro-batch 64 ảnh) → gpu-inference (ResNet-18 FP16 + channels_last + GPU resize/normalize) → Trả nhãn về PLC điều khiển băng chuyền`.
- **Giả định tải & cơ sở tin cậy:**
  - `peak_rps = 5,000 req/s`: Giả định mỗi trạm phân loại băng chuyền tốc độ cao đạt đỉnh `50 kiện/giây`, với `100 trạm` chạy song song giờ cao điểm (`100 × 50 = 5,000 req/s`, tương đương `20,000 img/s` do 4 góc camera/kiện).
  - `peak_to_avg = 3.0`: Bưu cục xử lý tập trung dồn toa vào khung giờ tối (18:00–22:00, gấp ~3 lần tải trung bình ngày là `5,000 / 3.0 ≈ 1,667 req/s`, tương đương `144 triệu kiện/ngày`).
  - `slo_p95_ms = 100 ms`: Với tốc độ băng chuyền ~`1.5–2.0 m/s` và khoảng cách từ cổng camera đến tay gạt là ~`0.3–0.5 m`, tổng thời gian khứ hồi phải dưới `100 ms` ở phân vị 95 để cơ cấu cơ khí kịp đóng/mở làn.
  - **Nếu giả định sai:** Nếu 2 giờ cao điểm có sự kiện flash-sale đẩy `peak_rps` vượt `5,000 → 7,500 req/s`, tầng `ingest-gateway` (dư địa đến `6 × 1,250 = 7,500 req/s` ở 100% tải) vẫn tiếp nhận được nhưng `gpu-inference` (`3 × 3,500 = 10,500 req/s` tối đa lý thuyết) sẽ chạm trần hàng đợi trước khi `HPA` kịp mở pod thứ 4 (`12 s` cold start); ngược lại nếu `peak_to_avg = 1.5`, hệ thống chỉ lãng phí ~1 replica min nên mức dư này chấp nhận được.

---

## 2. Nút thắt nằm ở đâu, và biết bằng cách nào (`evidence`)

Phân loại từng bước theo 3 nhóm nghẽn và dẫn chứng trực tiếp từ số đo ở **S1** (`results/s1.json`) và **S2** (`results/s2.json`):

1. **Tầng `ingest-gateway` — IO-bound (chờ mạng & TLS socket):**
   - Trong **S2 (`w3` socket 60 ms)**, `threads` đạt `7.33×` và `async` đạt `7.01×` trên 8 worker vì phần lớn thời gian thread/coroutine nằm chờ socket. Một gateway dùng event loop (`async` / `uvloop`) hoặc thread pool gánh tốt hàng nghìn kết nối mở đồng thời mà CPU rất thấp (`CPU_PER_BUSY = 15%` như `lab/s2/sim.py`).
2. **Tầng `preprocess-batcher` — CPU-bound (giải mã JPEG C-lib, đóng gói batch, routing Python):**
   - Trong **S1 (`bench_batch64` vs `bench_gpu_preproc`)**, việc chuyển resize/normalize từ CPU PIL sang GPU giúp thông lượng nhảy từ `4,666` lên `12,383 img/s` (`2.65×`), nên ở S3 toàn bộ resize `32×32 → 64×64` và normalize **bắt buộc đẩy sang GPU**; CPU ở `preprocess-batcher` chỉ làm decode JPEG (thư viện C `libjpeg-turbo` nhả GIL giống **`w2` trong S2**, nơi `threads` đạt **`6.29×`**) và logic điều phối Python (giống **`w1` trong S2**, có hệ số Amdahl **`s ≈ 0.13–0.21`** khi `spawn`, do đó phải giữ pool process/thread sống lâu thay vì spawn mới).
   - Ngoài ra, thí nghiệm **`shard` trong S2** chứng minh nếu chia tải theo mã kho (`HCM` chiếm 45%), độ lệch tải đạt `1.38×` và `hash()` mặc định gây mất/trùng kiện; dùng **consistent hashing (`blake2b`) trên toàn bộ `parcel_id`** đưa `imbalance` xuống **`1.02×`** (`0` mất/trùng trên 6,000 kiện).
3. **Tầng `gpu-inference` — GPU compute & batching-bound:**
   - Số đo **S1 (`results/s1.json`, `channels_last` + `amp` + `gpu_preproc`, `batch = 64`)** trên RTX 3060 12GB đạt **`X_gpu_img_s = 19,078.98 img/s`** (gấp `6.33×` baseline `3,015 img/s`), độ trễ **`p95_ms = 3.20 ms`**, và thời gian nạp/warmup model **`T_cold_s = 0.132 s`**.
   - Với `4 ảnh/kiện`, năng lực thô của 1 GPU là `19,079 / 4 ≈ 4,770 req/s`. Để chừa biên an toàn cho truyền tensor gRPC và micro-batch chưa đầy `64`, thiết kế ấn định công suất thực dụng `per_replica_rps = 3,500 req/s` (`14,000 img/s`).

---

## 3. Sizing (Công thức hàng đợi, định luật Little & Headroom)

Áp dụng công thức với $\lambda = 5,000\text{ req/s}$ (`load_share = 1.0` cho cả 3 tầng vì mọi kiện hàng đi nối tiếp qua cả 3 tầng):

$$\text{replicas}_{\text{peak}} = \left\lceil \frac{\lambda \cdot \text{share}}{X \cdot \rho} \right\rceil, \qquad L = \lambda \cdot W$$

| Tầng | `bound` | $X$ (`req/s`) | $\rho$ | Tính toán `replicas_peak` | `replicas_peak` | `replicas_min` | $W$ (`s`) | $L = \lambda W$ (`in_flight`) | `cold_start_s` |
|---|---|---:|---:|---|---:|---:|---:|---:|---:|
| `ingest-gateway` | `io` | 1,250 | 0.70 | $\lceil 5000 / (1250 \times 0.7) \rceil = \lceil 5.71 \rceil$ | **6** | **2** | 0.012 | **60.0** | 3.0 |
| `preprocess-batcher` | `cpu` | 1,000 | 0.70 | $\lceil 5000 / (1000 \times 0.7) \rceil = \lceil 7.14 \rceil$ | **8** | **3** | 0.018 | **90.0** | 5.0 |
| `gpu-inference` | `gpu` | 3,500 | 0.70 | $\lceil 5000 / (3500 \times 0.7) \rceil = \lceil 2.04 \rceil$ | **3** | **2** | 0.008 | **40.0** | 12.0 |

- **Ngân sách độ trễ tổng thể (end-to-end):** Tổng $W$ qua 3 tầng xử lý = `12 ms + 18 ms + 8 ms = 38 ms` (trong đó `gpu-inference` gồm `5 ms` max batch-wait + `3.20 ms` p95 CUDA từ S1 ≈ `8 ms`). Còn lại `100 - 38 = 62 ms` cho round-trip mạng từ 100 trạm về cụm và biến thiên đuôi.
- **Headroom khi scale-out ($\lambda \cdot T_{\text{cold}}$):**
  - Ở cấp độ **warmup model thuần (từ S1 `T_cold_s = 0.132 s`)**: một đợt mở pod sẽ có `5,000 × 0.132 ≈ 660 req` đến trong lúc model đang nạp/warmup kernel nếu không có sẵn replica nóng.
  - Ở cấp độ **Pod Kubernetes đầy đủ (`cold_start_s = 12.0 s` gồm pull image cache, khởi tạo runtime CUDA & warmup)**: $\lambda \cdot T_{\text{cold}} = 5,000 \times 12.0 = \mathbf{60,000\text{ req}}$ có thể đổ về trong 12 giây chờ pod thứ 3 lên Ready. Vì vậy ta bắt buộc: (1) giữ `replicas_min = 2` (gánh sẵn $2 \times 3,500 = 7,000\text{ req/s}$ ở mức 100%, vượt cả đỉnh `5,000 req/s` trong ngắn hạn khi tải $\rho$ tạm thời tăng từ `0.7` lên `0.71`), và (2) giới hạn hệ số dùng mục tiêu $\rho = 0.70$ để pod hiện hữu hấp thụ đủ đỉnh nhọn suốt 12 giây pod mới khởi động.
- *(Hệ thống sử dụng ResNet-18 phân loại ảnh ~44 MB FP16, không phải LLM nên không có KV cache; VRAM tiêu thụ mỗi replica < 1.2 GB trên card 12 GB).*

---

## 4. Kiến trúc và Tín hiệu Autoscaling

```mermaid
flowchart LR
  C["100 Trạm Camera<br/>(5,000 req/s peak = 20,000 img/s)"] -->|HTTPS / gRPC| IG["ingest-gateway<br/>Deployment (IO-bound)<br/>min: 2 · peak: 6<br/>Scale: concurrency"]
  IG -->|Consistent Hash<br/>blake2b(parcel_id)| PB["preprocess-batcher<br/>Deployment (CPU-bound)<br/>min: 3 · peak: 8<br/>Scale: queue_depth"]
  PB -->|Micro-batch 64 ảnh<br/>uint8 32x32, wait <= 5 ms| Q[("Inference Queue<br/>logix_inference_queue_depth")]
  Q -->|gRPC port 8000| GI["gpu-inference<br/>Deployment (GPU-bound · RTX 3060)<br/>min: 2 · peak: 3<br/>Scale: queue_depth"]
  GI -->|ResNet-18 FP16 channels_last<br/>p95 = 3.20 ms| IG
```

- **Loại tài nguyên cho cả 3 tầng:** Đều dùng Kubernetes **`Deployment`** (stateless serving chạy liên tục) kết hợp **`HorizontalPodAutoscaler (autoscaling/v2)`** với Prometheus Adapter để đọc metric tùy chỉnh. Không dùng serverless/Job cho luồng chính vì `cold_start_s = 12 s` của container CUDA quá lớn so với `SLO = 100 ms`.
- **Tại sao KHÔNG dùng CPU utilization để autoscale `ingest-gateway` và `gpu-inference`:**
  - Số đo **S2 (`results/s2.json`)** chứng minh trực tiếp: khi chạy `policy_cpu` (mô phỏng HPA theo CPU 60%), tác vụ chờ IO chỉ ngốn `15%` CPU ngay cả lúc bão hòa khiến autoscaler **không bao giờ kích hoạt (`scale_changes = 0`)**, đẩy **`p95_wait_s` lên `133 s`** và tỷ lệ vi phạm SLO lên **`91.6%`**.
  - Ngược lại, **`policy_queue`** (theo dõi hàng đợi và tính cả worker đang khởi động) đạt **`p95_wait_s = 0 s`**, **`0.0%` vi phạm SLO**, tổng chi phí giảm `56×` (`390.0` vs `21,865.8`).
  - Do đó: `ingest-gateway` scale theo **`concurrency`** (số kết nối/request đang mở), còn `preprocess-batcher` và `gpu-inference` scale theo **`queue_depth`** (`logix_inference_queue_depth`, target `averageValue = 15` batch/pod tương ứng tải đỉnh chuẩn bị mở rộng trước khi trễ chạm SLO).

---

## 5. Lựa chọn GPU & Chia sẻ cụm (`gpu` & Kueue)

- **Loại GPU & số lượng:** `NVIDIA GeForce RTX 3060 (12 GB VRAM)` (`sm_86`, đã đo thực nghiệm ở S1), cấu hình **`1` GPU/replica** — tối thiểu **`2` GPU** (chạy 24/7) và tối đa **`3` GPU** (4 tiếng cao điểm).
- **Chế độ chia sẻ GPU — Chọn `dedicated` (1 GPU trọn vẹn/pod) thay vì time-slicing / MPS / MIG:**
  1. **Không chọn `MIG`:** RTX 3060 (`sm_86`) là GPU dòng tiêu dùng/workstation phổ thông, **không hỗ trợ phần cứng MIG** (chỉ có từ A100/H100 trở lên).
  2. **Không chọn `time-slicing` hay `MPS` trên cùng 1 GPU cho inference thời gian thực:** Model ResNet-18 khi gộp batch 64 đã chiếm tốt Tensor Core với `p95 = 3.20 ms`, không bị bỏ phí quá nhiều compute như model nhỏ batch=1; nếu bật time-slicing cho nhiều pod dùng chung 1 GPU, việc chuyển đổi ngữ cảnh (context switch) trên GPU sẽ gây nhiễu đuôi độ trễ (`tail latency`) vượt `SLO 100 ms`, còn `MPS` không cô lập lỗi bộ nhớ (1 pod OOM kéo sập tất cả pod dùng chung).
  3. **Chia sẻ tài nguyên cụm giữa các team qua `Kueue`:** Dù mỗi pod giữ `dedicated` GPU, toàn cụm không lãng phí GPU ban đêm: ban ngày/giờ cao điểm (06:00–22:00), hàng đợi inference giữ quota ưu tiên (`PriorityClass: high`) cho `2–3` GPU. Đêm khuya/ngoài giờ cao điểm (hoặc khi cụm có thêm node GPU dự phòng), batch training/retrain model dùng **`Kueue` (`Cohort` cho phép mượn/thu hồi - borrowing & preemption)** tận dụng các GPU nhàn rỗi và tự động nhường lại ngay khi `HPA` kéo pod `gpu-inference` thứ 3 lên.

---

## 6. Manifest cho tầng quan trọng nhất (`submission/s3/manifests/`)

Tầng `gpu-inference` được cụ thể hóa bằng 3 file YAML (đều vượt qua parser và kiểm tra của `run.py s3 check`):
1. [01-gpu-inference-deployment.yaml](manifests/01-gpu-inference-deployment.yaml): Khai báo `Deployment` `logix-gpu-inference` (`replicas: 2`), gắn biến môi trường khớp cấu hình S1 (`BATCH_SIZE=64`, `PRECISION=fp16`, `MEMORY_FORMAT=channels_last`), yêu cầu nguyên `nvidia.com/gpu: 1` (cả `requests` và `limits`), và khai báo `readinessProbe` trỏ `/ready` (chỉ trả HTTP 200 sau khi load weights + chạy 1 batch warmup xong, khớp `T_cold_s = 0.132 s`).
2. [02-gpu-inference-service.yaml](manifests/02-gpu-inference-service.yaml): Khai báo `Service` `ClusterIP` mở cổng `8000` (gRPC inference) và `8080` (metrics `/metrics` & health `/ready`, `/live`).
3. [03-gpu-inference-hpa.yaml](manifests/03-gpu-inference-hpa.yaml): Khai báo `HorizontalPodAutoscaler` (`autoscaling/v2`), `minReplicas: 2`, `maxReplicas: 3`, scale theo external metric `logix_inference_queue_depth` (`averageValue: "15"`), với chính sách **`scaleUp` tức thì (`stabilizationWindowSeconds: 0`)** để kịp phản ứng trước cold start và **`scaleDown` trễ `60 s`** (tương tự cơ chế hysteresis của `policy_queue` ở S2 để tránh scale-down rồi phải trả giá cold start `12 s` ngay sau đó).

---

## 7. Khi nó hỏng (`failure_modes`)

| # | Tình huống hỏng đặc thù của ứng dụng | Tín hiệu phát hiện (`detect`) | Phản ứng & giảm tác động (`respond`) |
|---|---|---|---|
| 1 | **Lệch tải theo trạm/kho lớn (`HCM` chiếm 45% lưu lượng):** Nếu định tuyến theo tiền tố mã kho, một replica `preprocess-batcher` bị quá tải cục bộ dù tổng tải cụm mới đạt ~50%. | `queue_depth_per_shard > 2× median` hoặc `p95_latency_by_depot > 60 ms`. | Áp dụng **consistent hashing (`blake2b`) trên toàn bộ `parcel_id`** (kết quả S2 giảm lệch từ `1.38×` xuống **`1.02×`**) để chia đều gói hàng `HCM` sang tất cả replica. |
| 2 | **Kẹt micro-batch hoặc ảnh camera bị lỗi giải mã JPEG:** Khi 1 trạm ngoài giờ cao điểm gửi chậm hoặc camera bẩn gửi frame hỏng làm việc gom đủ `batch = 64` bị treo vô thời hạn. | `batch_wait_timeout_rate` hoặc `jpeg_decode_error_rate > 1%`. | Ép **ngưỡng chờ gom batch tối đa `5 ms`** (`max_batch_wait = 5 ms`) để đẩy ngay batch non sang GPU; riêng ảnh lỗi decode thì trả mã fallback sang đầu đọc mã vạch (barcode) tại băng chuyền thay vì làm trễ cả batch 63 ảnh khác. |
| 3 | **Pod GPU mới scale-out nhận request khi chưa warmup CUDA/AMP:** Nếu pod mới mở trong đợt sóng tải nhận ngay traffic khi chưa biên dịch/chọn kernel cuDNN, batch đầu tiên chịu trễ cold start làm vọt p95 toàn cụm. | `readinessProbe /ready` báo lỗi hoặc `p95_inference_ms > 50 ms` trên pod mới tạo. | Chạy bắt buộc **1 dummy batch warmup** (`0.132 s` theo S1) trong entrypoint trước khi `/ready` trả HTTP `200`, đồng thời giữ **`replicas_min = 2`** luôn nóng và `HPA scaleDown` trễ 60 giây. |

---

## 8. Chi phí và phương án rẻ hơn (`cost`)

- **Cấu trúc chi phí thiết kế hiện tại:**
  - Đơn giá tham chiếu thuê/vận hành **RTX 3060 12 GB** kèm CPU/RAM host overhead: **`$0.20 / GPU-giờ`** (tham khảo thị trường marketplace/cloud như Vast.ai ~`$0.10–$0.36/h`).
  - **Mức tối thiểu (`replicas_min = 2` chạy 24/24):** $2 \times 24 = \mathbf{48.0\text{ GPU-giờ/ngày}} \implies \mathbf{\$9.60\text{/ngày}}$ (`~$288/tháng`).
  - **Mức cao điểm (4 giờ cao điểm chạy 3 GPU + 20 giờ thường chạy 2 GPU):** $(4 \times 3) + (20 \times 2) = \mathbf{52.0\text{ GPU-giờ/ngày}} \implies \mathbf{\$10.40\text{/ngày}}$ (`~$312/tháng`).
  - **Chi phí trên mỗi 1,000 request:** Với lưu lượng trung bình ngày $\lambda_{\text{avg}} = 5,000 / 3.0 = 1,666.67\text{ req/s} \implies 144,000,000\text{ req/ngày} = 144,000\text{ nghìn req/ngày}$:
    $$\text{USD / 1k req} = \frac{\$10.40}{144,000} \approx \mathbf{\$0.000072 / 1,000\text{ requests}}$$
- **Một phương án rẻ hơn và cái giá phải trả:**
  - **Phương án:** Biên dịch model sang **TensorRT INT8** (kết hợp **Spot/Preemptible GPU** giá ~`$0.08/GPU-giờ` cho replica thứ 2–3). Với TensorRT INT8 trên RTX 3060, thông lượng có thể tăng thêm `~1.8–2.2×` (`~35,000–40,000 img/s/GPU`), giúp giảm số GPU cao điểm từ `3 → 2` GPU và ngoài giờ từ `2 → 1` GPU (~`28 GPU-giờ/ngày`), hạ chi phí xuống chỉ còn **`~$2.24–$3.50/ngày`** (tiết kiệm **66–78%** chi phí GPU).
  - **Cái giá phải trả (đánh đổi):** (1) **Độ chính xác & công sức vận hành:** Lượng tử hóa INT8 cần tập calibration đại diện cho đủ mọi điều kiện ánh sáng/bao bì tại 100 trạm và có nguy cơ giảm nhẹ accuracy/agreement dưới ngưỡng 98% nếu phân bố ảnh đổi theo mùa; (2) **Rủi ro gián đoạn:** Spot instance có thể bị thu hồi bất ngờ trong 30 giây cảnh báo, buộc hệ thống vẫn phải giữ ít nhất `1` pod On-Demand làm mỏ neo để không sập toàn bộ băng chuyền; (3) **Độ phức tạp deploy:** Engine TensorRT bị khóa cứng theo đúng GPU `sm_86` và phiên bản TensorRT/cuDNN, làm chậm vòng lặp cập nhật model so với PyTorch `amp + channels_last`.
