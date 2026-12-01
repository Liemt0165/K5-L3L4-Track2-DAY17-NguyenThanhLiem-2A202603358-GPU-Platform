# S2 · Phân tích song song hóa, chia dữ liệu và Autoscaler (2A202603358)

## 1. Khắc phục lỗi `spawn` & Executor trước khi đo Matrix

Trên Windows 11 (và khi ép `spawn` trên mọi hệ điều hành), tiến trình con khởi tạo một Python interpreter mới và **import lại module từ đầu** thay vì nhân bản bộ nhớ bằng `fork`:
- **`lab/s2/demo_spawn.py` (commit `fb76396`):** Starter đặt lệnh tạo `ProcessPoolExecutor` ở mức module top-level, khiến mỗi worker con khi import lại file lại tiếp tục đệ quy tạo pool mới và báo `RuntimeError`. Em bọc phần khởi tạo pool vào hàm `main()` dưới chốt chặn `if __name__ == "__main__":` để chỉ tiến trình cha thực thi.
- **`lab/s2/executors.py` (commit `fb76396`):** `run_processes` của starter truyền `lambda t: fn(*t)` vào `ex.map(...)` — hàm ẩn danh `lambda` không thể serialize bằng `pickle` để gửi sang tiến trình con dưới `spawn`. Em thay bằng hàm mức top-level `_apply(item)` kết hợp `mp.get_context("spawn")`. Với `run_async`, em dùng `asyncio.Semaphore(n)` giới hạn tối đa `n` coroutine chạy đồng thời và `asyncio.gather(...)` để bảo toàn đúng thứ tự kết quả đầu ra.

---

## 2. Dự đoán vs Số đo Matrix (`n_workers = 8`, lưu trước tại commit `30215a2`)

Số lượng tác vụ theo bộ đo (`lab/s2/measure.py`): `w1 = 16` tasks (`1.764 s` tuần tự), `w2 = 16` tasks (`1.343 s` tuần tự), `w3 = 96` tasks (`6.415 s` tuần tự).

| Workload | Mode | Dự đoán (`predictions.yaml`) | Số đo thực tế | Thời gian (`s`) | Giải thích đối chiếu & nguyên nhân lệch |
|---|---|---:|---:|---:|---|
| `w1` (Python thuần) | `threads` | 1.0× | **1.02×** | 1.723 | **Khớp dự đoán:** Vòng lặp số học Python thuần giữ GIL liên tục nên 8 thread chỉ luân phiên chạy tuần tự trên 1 nhân tại mỗi thời điểm. |
| `w1` (Python thuần) | `processes` | 5.5× | **3.00×** | 0.587 | **Đoán cao hơn thực tế (`5.5×` vs `3.00×`):** Đã tính đến hao hụt nhưng đánh giá thấp chi phí `spawn` trên Windows cho bài toán ngắn. 16 task chia 8 process chỉ tốn ~`0.22 s` tính toán thực, nhưng `time_one` đo trọn vòng đời tạo mới 8 tiến trình Python + import lại module + IPC tốn thêm ~`0.37 s` cố định, ghìm tổng thời gian ở `0.587 s`. |
| `w1` (Python thuần) | `async` | 1.0× | **1.01×** | 1.748 | **Khớp dự đoán:** Tác vụ CPU đồng bộ chạy trong 1 event loop đơn luồng không có điểm `await` IO nào để chồng lấp. |
| `w2` (`sha256` 160 MB) | `threads` | 5.5× | **6.29×** | 0.214 | **Cao hơn nhẹ so với dự đoán (`5.5×` vs `6.29×`):** `hashlib.sha256.update` thực thi trong thư viện C (OpenSSL) và **nhả GIL** hoàn toàn khi băm 160 khối 1 MB; 8 thread đọc chung bộ đệm `_BLOCK` trong cùng không gian địa chỉ mà không tốn chi phí copy hay khởi tạo process trên CPU 16 luồng. |
| `w2` (`sha256` 160 MB) | `processes` | 4.5× | **2.72×** | 0.494 | **Đoán cao hơn thực tế (`4.5×` vs `2.72×`):** Phần băm thực tế trên 8 nhân chỉ mất ~`0.21 s` (như `threads`), nhưng `ProcessPoolExecutor` dưới `spawn` phải chịu ~`0.28 s` chi phí cố định khởi chạy 8 interpreter con và cấp phát lại `_BLOCK` 1 MB ở từng process trước khi làm vỏn vẹn 2 task/worker (`1.343 / 0.494 = 2.72×`). |
| `w2` (`sha256` 160 MB) | `async` | 1.0× | **1.00×** | 1.337 | **Khớp tuyệt đối:** Dù hàm C nhả GIL, `asyncio` chỉ chạy trên 1 OS thread duy nhất nên mỗi lệnh gọi `w2_checksum` vẫn chặn event loop cho đến khi xong. |
| `w3` (Socket 60 ms) | `threads` | 7.5× | **7.33×** | 0.875 | **Rất sát dự đoán:** 96 request chia 8 thread tương đương 12 lượt chờ mạng `60 ms` nối tiếp (`12 × 66.8 ms ≈ 0.80 s`) cộng chi phí tạo/đóng socket loopback. |
| `w3` (Socket 60 ms) | `processes` | 6.5× | **5.45×** | 1.177 | **Thấp hơn dự đoán (`6.5×` vs `5.45×`):** Phần chênh `1.177 - 0.875 ≈ 0.30 s` so với `threads` chính là chi phí cố định `spawn` 8 worker process trên Windows. Vì tổng thời gian chờ IO dài hơn `w1`/`w2`, overhead cố định được khấu hao tốt hơn nên vẫn đạt `5.45×`. |
| `w3` (Socket 60 ms) | `async` | 7.8× | **7.01×** | 0.915 | **Thấp hơn nhẹ so với dự đoán (`7.8×` vs `7.01×`):** Với giới hạn `Semaphore(8)` nhỏ, ưu thế nhẹ bộ nhớ của coroutine chưa vượt qua `threads`, trong khi `asyncio.run` tốn chi phí dựng/hủy `ProactorEventLoop` trên Windows và tuần tự `await writer.wait_closed()` cho từng kết nối trong 96 kết nối. |

---

## 3. Đường cong Scaling W1 & Định luật Amdahl (`results/s2/scale_w1_processes.json`)

Công thức định luật Amdahl với $s$ là tỷ phần tuần tự không song song hóa được:

$$S(n) = \frac{1}{s + \frac{1 - s}{n}} \implies s = \frac{\frac{1}{S(n)} - \frac{1}{n}}{1 - \frac{1}{n}}$$

| Số process `n` | Thời gian (`s`) | Speed-up $S(n) = T(1)/T(n)$ | Hiệu suất $S(n)/n$ | Hệ số $s$ điểm nối |
|---:|---:|---:|---:|---:|
| 1 | 1.990 | 1.00× | 100.0% | — |
| 2 | 1.143 | 1.74× | 87.0% | 0.149 |
| 4 | 0.692 | 2.88× | 71.9% | 0.130 |
| 8 | 0.619 | 3.22× | 40.2% | 0.213 |

- **Ước lượng `s` và ý nghĩa thực tế:**
  - Nếu khớp bình phương tối tiểu tuyến tính $1 - 1/S(n) = (1 - s)(1 - 1/n)$ trên toàn dải $n \in \{1, 2, 4, 8\}$, ta thu được **`s ≈ 0.173` (17.3%)** (dao động `0.130–0.213` tùy điểm đo). Theo định luật Amdahl, ngay cả khi tăng số nhân lên vô hạn ($n \to \infty$), tốc độ tăng tốc tối đa bị chặn cứng ở trần $S_{\max} = 1/s \approx \mathbf{5.78\times}$ (và với $s = 0.213$ tại $n=8$ thì trần chỉ còn $4.69\times$).
  - Bản thân phép tính `w1_route_cost` trên 16 task là độc lập hoàn toàn (về mặt thuật toán $s \approx 0$), nhưng trong thực tế chạy `ProcessPoolExecutor` với `spawn` trên Windows, **phần không song song hóa được (`~17%–21%`) chính là thời gian quản trị hạ tầng**: khởi tạo tiến trình con của OS, nạp lại interpreter Python, import module, đóng gói `pickle` tham số/kết quả qua pipe và thu dọn pool. Minh chứng rõ nhất: ngay tại `n = 1`, chạy qua `ProcessPoolExecutor` mất `1.990 s` trong khi chạy trực tiếp `w1/sequential` chỉ mất `1.764 s` (~`0.226 s` overhead thuần của pool 1 worker). Hơn nữa, khi lên `n = 8`, hệ số $s$ biểu kiến tăng từ `0.130` lên `0.213` và hiệu suất rơi xuống `40.2%` vì chi phí `spawn` đồng thời 8 tiến trình tăng theo $n$ chứ không đứng yên, đồng thời 16 task chia 8 worker khiến mỗi process chỉ xử lý đúng 2 task rồi tắt. Bài học trực tiếp cho S3: với worker xử lý Python CPU-bound, phải dùng **long-lived worker pool khởi tạo sẵn** thay vì `spawn` tiến trình mới theo từng đợt request.

---

## 4. Chia dữ liệu không chung bộ nhớ (`results/s2/shard.json`, commit `a59237e`)

- **Hiện tượng trên starter gốc (6,000 kiện / 4 process):** Chỉ có `913` kiện xử lý đúng 1 lần, **`1,764` kiện bị xử lý trùng**, **`3,323` kiện bị bỏ sót**, và hệ số lệch tải `imbalance = 1.38×` (> ngưỡng `1.25×`).
- **Hai lỗi độc lập và cách khắc phục trong `lab/s2/shard.py`:**
  1. **Lỗi mất/trùng kiện do `hash()` ngẫu nhiên hóa giữa các process (`spawn`):** Từ Python 3.3+, hàm tích hợp `hash(str)` dùng `PYTHONHASHSEED` ngẫu nhiên riêng cho từng tiến trình Python mới khởi động. Vì 4 worker được tạo bằng `spawn` không chia sẻ bộ nhớ hay seed băm, cùng một chuỗi khóa có giá trị `hash(key) % 4` khác nhau ở mỗi worker — dẫn tới có kiện khớp nhiều worker (trùng) và có kiện không khớp worker nào (mất). **Cách sửa:** Thay `hash(key)` bằng hàm băm xác định liên tiến trình `hashlib.blake2b(key.encode("utf-8"), digest_size=8)`.
  2. **Lỗi lệch tải (`imbalance = 1.38×`) do chọn khóa chia theo mã kho (`depot`):** Starter cắt `parcel_id.split("-")[0]` chỉ lấy tên kho (`HCM`, `HN`,...). Trong tập dữ liệu `distdata.py`, kho `HCM` chiếm tới `9/20 = 45%` tổng số kiện (~2,700 kiện), nên mọi kiện `HCM` đều bị gom vào duy nhất 1 worker. **Cách sửa:** Giữ nguyên toàn bộ mã định danh `parcel_id` (`depot-route-sequence`, ví dụ `HCM-0042-0000137`) làm `shard_key` để các kiện thuộc cùng một kho lớn được rải đều qua cả 4 worker.
- **Kết quả kiểm chứng sau khi sửa:** `processed_once = 6,000/6,000`, `duplicates = 0`, `missing = 0`; số kiện trên 4 worker lần lượt là `1,495`, `1,526`, `1,502`, `1,477` (thời gian chạy `0.81–0.86 s`), đưa **`imbalance = 1.017×` (`1.02×` ≤ 1.25)**.

---

## 5. So sánh Autoscaler: `policy_cpu` vs `policy_queue` (`seed = 1435`, `T_cold = 0.132 s`, commit `2ef6a2f`)

| Chỉ số | `policy_cpu` (`autoscale_cpu_sim.json`) | `policy_queue` (`autoscale_queue_sim.json`) | Chênh lệch / Ý nghĩa |
|---|---:|---:|---|
| Số task phục vụ (`served`) | 1,702 | 1,702 | Cùng kịch bản tải đầu vào |
| Độ trễ chờ p95 (`p95_wait_s`) | **133 s** | **0 s** | Giảm 133 s chờ hàng đợi |
| Tỷ lệ vi phạm SLO > 2s (`slo_violation_rate`) | **91.60%** | **0.00%** | Triệt tiêu hoàn toàn vi phạm SLO |
| Tài nguyên tiêu thụ (`worker_seconds`) | 215.0 | 390.0 | `+81.4%` worker-giây để đón đỉnh tải |
| Tổng giây trễ quá SLO (`late_task_seconds`) | 108,254.0 | 0.0 | Không phát sinh phạt trễ hạn |
| **Tổng chi phí (`cost = worker_s + 0.2 × late_s`)** | **21,865.8** | **390.0** | **Giảm 56.1× tổng chi phí** |
| Số lần đổi quy mô (`scale_changes`) | 0 | 6 | Phản ứng linh hoạt theo tải và hạ tải có trễ |

- **Vì sao `policy_cpu` (kiểu HPA theo CPU) thất bại hoàn toàn?**
  Trong mô phỏng phục vụ tác vụ IO-bound (`lab/s2/sim.py`), một worker dù đang bận 100% công suất (`8 tasks/s`) cũng chỉ tiêu thụ `CPU_PER_BUSY = 15%` CPU (phần lớn thời gian luồng nằm chờ mạng/GPU trả kết quả). Do `policy_cpu` đặt ngưỡng mục tiêu `target = 60%` CPU, tỉ số `obs.cpu / target` không bao giờ vượt quá `0.15 / 0.60 = 0.25 < 1.0`. Hệ quả là `policy_cpu` **mù hoàn toàn trước hàng đợi đang phình to**: nó giữ nguyên `1` worker duy nhất (`scale_changes = 0`) suốt 215 giây, làm 91.6% khách hàng phải chờ quá 2 giây (`p95_wait_s = 133 s`) và chịu khoản phạt `0.2 × 108,254 = 21,650.8` đơn vị chi phí.
- **Cơ chế và sự đánh đổi của `policy_queue`:**
  - `policy_queue` (`lab/s2/policy.py`) ước lượng lưu lượng đến từ tốc độ phục vụ cộng biến thiên hàng đợi (`arr_est = running + Δwaiting / Δt`, làm mượt bằng EMA) kết hợp tốc độ cần xả backlog hiện hữu trong khoảng `drain_horizon = max(DECIDE_EVERY, 0.4 * cold_s)`, rồi chia cho `capacity × 0.85`. Quan trọng nhất, policy tính `current = obs.ready + obs.starting` để **ghi nhận các worker đang trong giai đoạn `cold_s` khởi động** (tránh gọi chồng chéo gấp đôi khi `cold_s` dài 10–40 s), không bao giờ giảm worker khi `waiting > 0`, và áp dụng cửa sổ giữ đỉnh `15–30 s` khi scale-down để không phải trả giá cold start lặp lại nếu tải nhấp nhô.
  - **Đánh đổi:** `policy_queue` chủ động trả thêm `175` worker-giây (`390.0` so với `215.0`, tức tăng `1.81×` chi phí hạ tầng thuần) để duy trì dư địa worker đón sóng truy cập, đổi lại xóa bỏ toàn bộ `108,254` task-giây trễ hạn (`p95_wait_s = 0 s`) và hạ tổng hàm mục tiêu chi phí xuống **56 lần** (`390.0` vs `21,865.8`). Khi kiểm thử chéo trên 6 cặp `(seed, T_cold ∈ {10s..40s})` của bộ chấm công khai (`results/score_public.json`), `policy_queue` đều giữ tổng chi phí thấp hơn policy tham chiếu (`×0.55` đến `×0.95`).

---

## 6. Bonus · Stretch S2 (`gloo` All-Reduce & Python 3.14t Free-Threaded)

### 6.1. `torch.distributed` (`gloo`, CPU) All-Reduce so với công thức Ring (`allreduce_gloo.py`, `results/s2/bonus_allreduce.json`)

Chạy `dist.all_reduce(SUM)` bằng backend `gloo` trên CPU với `N ∈ {2, 3, 4}` tiến trình (`spawn`, `USE_LIBUV=0`, `GLOO_SOCKET_IFNAME="Loopback Pseudo-Interface 1"`), so sánh thời gian đo trung vị với công thức Ring All-Reduce $T_{\text{ring}} = \frac{2(N-1)}{N} \cdot \frac{S}{B}$ (với băng thông hiệu dụng ước lượng tại $S = 128\text{ MB}$ là $B \approx 468.3\text{ MB/s} = 0.457\text{ GB/s}$):

| Kích thước $S$ | $N$ | Hệ số Ring $\frac{2(N-1)}{N}$ | Đo thực tế (`ms`) | Dự báo Ring (`ms`) | Tỷ số Đo / Ring |
|---:|---:|---:|---:|---:|---:|
| 4 MB | 2 | 1.000 | 7.15 | 8.54 | 0.84× |
| 4 MB | 3 | 1.333 | 5.36 | 11.39 | 0.47× |
| 4 MB | 4 | 1.500 | 6.76 | 12.81 | 0.53× |
| 16 MB | 2 | 1.000 | 69.38 | 34.17 | 2.03× |
| 16 MB | 3 | 1.333 | 20.05 | 45.56 | 0.44× |
| 16 MB | 4 | 1.500 | 28.98 | 51.25 | 0.57× |
| 64 MB | 2 | 1.000 | 355.60 | 136.67 | 2.60× |
| 64 MB | 3 | 1.333 | 88.11 | 182.23 | 0.48× |
| 64 MB | 4 | 1.500 | 130.00 | 205.01 | 0.63× |
| 128 MB | 2 | 1.000 | 754.98 | 273.35 | 2.76× |
| 128 MB | 3 | 1.333 | 241.10 | 364.46 | 0.66× |
| 128 MB | 4 | 1.500 | 364.05 | 410.02 | 0.89× |

- **Nhận xét:** Trên `N = 3` và `N = 4`, khi tăng kích thước từ `4 MB → 128 MB`, thời gian tăng gần tuyến tính theo $S$ và $N=4$ chậm hơn $N=3$ khoảng `1.45×–1.51×` (tổng hợp từ hệ số ring $1.50/1.333 = 1.125$ và chia sẻ băng thông bus bộ nhớ trên 1 máy). Riêng trường hợp `N = 2` ở kích thước lớn (`64–128 MB`) chậm hơn hẳn `N = 3, 4` (`2.60×–2.76×` đường ring trung bình) vì mọi tiến trình đều giao tiếp qua TCP loopback trên cùng 1 máy Windows và Gloo chọn đường truyền/chunking giữa đúng 2 peer không chồng lấp nhiều nhánh truyền như vòng 3–4 node. Ở `4 MB`, dữ liệu nằm gọn trong bộ đệm socket/L3 cache nên đạt tốc độ tốt hơn ngoại suy băng thông lớn.

### 6.2. W1 `threads` trên Python 3.12 (GIL) vs Python 3.14t Free-Threaded (`w1_314t.py`)

Chạy cùng 16 task `w1_route_cost` (`800,000` bước Python thuần/task) với `ThreadPoolExecutor(max_workers=8)`:

| Runtime | Trạng thái GIL | Tuần tự (`s`) | 8 Threads (`s`) | Speed-up | Bằng chứng |
|---|---|---:|---:|---:|---|
| Python `3.12.2` | `gil_enabled = True` | 2.5884 | 2.4681 | **1.05×** | [bonus_w1_py312.json](../../results/s2/bonus_w1_py312.json) |
| Python `3.14.7+freethreaded` | `gil_enabled = False` | 1.6770 | 0.2979 | **5.63×** | [bonus_w1_py314t.json](../../results/s2/bonus_w1_py314t.json) |

- **Vì sao kết quả thay đổi:** Python 3.14t (`--disable-gil`, PEP 703) gỡ bỏ khóa toàn cục GIL bằng cơ chế đếm tham chiếu thiên vị theo luồng và khóa mịn ở mức đối tượng. Nhờ đó 8 luồng trong `ThreadPoolExecutor` chạy song song thật sự trên 8 nhân CPU thay vì xếp hàng tranh 1 GIL như Python 3.12 (`1.05×`), đạt **`5.63×`** — thậm chí nhanh gần gấp đôi so với `ProcessPoolExecutor(8)` ở S2 (`0.587 s`) vì không hề tốn chi phí `spawn` tiến trình hay `pickle`.

