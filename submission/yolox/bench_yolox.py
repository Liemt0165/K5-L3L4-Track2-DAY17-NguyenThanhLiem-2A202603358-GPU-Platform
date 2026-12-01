"""Bonus Challenge: YOLOX-tiny inference benchmark & ONNX Runtime GPU comparison."""
from __future__ import annotations

import json
import os
import statistics
import sys
import time
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
YOLOX_REPO = ROOT / "data" / "yolox" / "YOLOX-0.3.0"
CKPT_PATH = ROOT / "data" / "yolox" / "yolox_tiny.pth"
IMG_PATH = YOLOX_REPO / "assets" / "dog.jpg"
ONNX_PATH = ROOT / "data" / "yolox" / "yolox_tiny.onnx"
OUT_JSON = ROOT / "results" / "yolox" / "bench_yolox.json"

# Allow minimal inference runtime without building pycocotools Cython extension
if str(YOLOX_REPO) not in sys.path:
    sys.path.insert(0, str(YOLOX_REPO))
for mod_name in ("pycocotools", "pycocotools.coco", "pycocotools.cocoeval"):
    if mod_name not in sys.modules:
        m = types.ModuleType(mod_name)
        if mod_name.endswith(".coco"):
            m.COCO = object
        if mod_name.endswith(".cocoeval"):
            m.COCOeval = object
        sys.modules[mod_name] = m

import cv2
import numpy as np
import torch

# Ensure PyTorch's CUDA 12 / cuDNN 9 DLLs are visible to onnxruntime-gpu on Windows
_torch_lib = os.path.join(os.path.dirname(torch.__file__), "lib")
if os.path.isdir(_torch_lib):
    os.environ["PATH"] = _torch_lib + os.pathsep + os.environ.get("PATH", "")
    if hasattr(os, "add_dll_directory"):
        os.add_dll_directory(_torch_lib)

import onnxruntime as ort
from yolox.data.data_augment import ValTransform
from yolox.exp import get_exp
from yolox.models.network_blocks import SiLU
from yolox.utils import postprocess, replace_module

INPUT_SIZE = (416, 416)
WARMUP = 10
ITERS = 50


def _sync():
    torch.cuda.synchronize()


def _load_model():
    exp = get_exp(None, "yolox-tiny")
    model = exp.get_model().cuda().eval()
    ckpt = torch.load(CKPT_PATH, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model"])
    model = replace_module(model, torch.nn.SiLU, SiLU)
    return exp, model


def _bench_pytorch(model, img_bgr, exp, batch: int, fp16: bool, channels_last: bool) -> dict:
    preproc = ValTransform(legacy=False)
    # Build input batch
    x_one, _ = preproc(img_bgr, None, INPUT_SIZE)
    x_cpu = torch.from_numpy(np.repeat(x_one[None, ...], batch, axis=0)).contiguous()
    if channels_last:
        m = model.to(memory_format=torch.channels_last)
        x_gpu = x_cpu.cuda().to(memory_format=torch.channels_last)
    else:
        m = model.to(memory_format=torch.contiguous_format)
        x_gpu = x_cpu.cuda()

    def _run_forward(xb):
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16, enabled=fp16):
            return m(xb)

    # Warmup (GPU forward)
    for _ in range(WARMUP):
        _ = _run_forward(x_gpu)
    _sync()

    # 1) Measure GPU forward only (like infer_step on pre-staged tensor)
    fwd_ms = []
    for _ in range(ITERS):
        _sync()
        t0 = time.perf_counter()
        out = _run_forward(x_gpu)
        _sync()
        fwd_ms.append((time.perf_counter() - t0) * 1000.0)

    # 2) Measure CPU preproc + H2D + GPU forward + CPU postprocess(NMS) end-to-end
    pre_ms, h2d_ms, nms_ms, e2e_ms = [], [], [], []
    for _ in range(min(ITERS, 30)):
        t0 = time.perf_counter()
        arr = np.stack([preproc(img_bgr, None, INPUT_SIZE)[0] for _ in range(batch)], axis=0)
        t1 = time.perf_counter()
        xb = torch.from_numpy(arr).cuda()
        if channels_last:
            xb = xb.to(memory_format=torch.channels_last)
        _sync()
        t2 = time.perf_counter()
        out = _run_forward(xb)
        _sync()
        t3 = time.perf_counter()
        _ = postprocess(out.float(), exp.num_classes, 0.25, 0.45, class_agnostic=True)
        t4 = time.perf_counter()
        pre_ms.append((t1 - t0) * 1000.0)
        h2d_ms.append((t2 - t1) * 1000.0)
        nms_ms.append((t4 - t3) * 1000.0)
        e2e_ms.append((t4 - t0) * 1000.0)

    med_fwd = statistics.median(fwd_ms)
    q_fwd = statistics.quantiles(fwd_ms, n=20)[18]
    med_e2e = statistics.median(e2e_ms)
    return {
        "batch": batch,
        "fp16": fp16,
        "channels_last": channels_last,
        "gpu_fwd_median_ms": round(med_fwd, 3),
        "gpu_fwd_p95_ms": round(q_fwd, 3),
        "gpu_fwd_img_s": round(batch / (med_fwd / 1000.0), 1),
        "cpu_preproc_median_ms": round(statistics.median(pre_ms), 3),
        "h2d_median_ms": round(statistics.median(h2d_ms), 3),
        "cpu_nms_median_ms": round(statistics.median(nms_ms), 3),
        "e2e_median_ms": round(med_e2e, 3),
        "e2e_img_s": round(batch / (med_e2e / 1000.0), 1),
    }


def _bench_ort(model, img_bgr, exp, batches=(1, 16)) -> dict:
    preproc = ValTransform(legacy=False)
    x_one, _ = preproc(img_bgr, None, INPUT_SIZE)
    dummy = torch.from_numpy(x_one[None, ...]).cuda()

    # Export ONNX with dynamic batch size (use batch=2 dummy to avoid 0/1 specialization in torch.export)
    model_fp32 = model.to(memory_format=torch.contiguous_format)
    dummy_export = dummy.repeat(2, 1, 1, 1)
    dynamic_shapes = {"x": {0: torch.export.Dim("batch", min=1, max=64)}}
    try:
        torch.onnx.export(
            model_fp32,
            (dummy_export,),
            str(ONNX_PATH),
            input_names=["images"],
            output_names=["output"],
            opset_version=18,
            dynamo=True,
            dynamic_shapes=dynamic_shapes,
        )
    except Exception:
        torch.onnx.export(
            model_fp32,
            (dummy,),
            str(ONNX_PATH),
            input_names=["images"],
            output_names=["output"],
            opset_version=12,
            dynamo=False,
            dynamic_axes={"images": {0: "batch"}, "output": {0: "batch"}},
        )

    sess = ort.InferenceSession(str(ONNX_PATH), providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
    active_providers = sess.get_providers()

    with torch.no_grad():
        pt_out = model_fp32(dummy).float().cpu().numpy()
    ort_out = sess.run(None, {"images": x_one[None, ...]})[0]

    abs_diff = np.abs(pt_out - ort_out)
    pt_det = postprocess(torch.from_numpy(pt_out), exp.num_classes, 0.25, 0.45, class_agnostic=True)[0]
    ort_det = postprocess(torch.from_numpy(ort_out), exp.num_classes, 0.25, 0.45, class_agnostic=True)[0]
    det_diff = float((pt_det - ort_det).abs().max().item()) if (pt_det is not None and ort_det is not None and pt_det.shape == ort_det.shape) else None

    per_batch = {}
    for b in batches:
        inp = np.repeat(x_one[None, ...], b, axis=0)
        for _ in range(WARMUP):
            _ = sess.run(None, {"images": inp})
        lat = []
        for _ in range(ITERS):
            t0 = time.perf_counter()
            _ = sess.run(None, {"images": inp})
            lat.append((time.perf_counter() - t0) * 1000.0)
        med = statistics.median(lat)
        p95 = statistics.quantiles(lat, n=20)[18]
        per_batch[str(b)] = {
            "median_ms": round(med, 3),
            "p95_ms": round(p95, 3),
            "img_s": round(b / (med / 1000.0), 1),
        }

    return {
        "onnx_size_mb": round(ONNX_PATH.stat().st_size / (1024 * 1024), 2),
        "providers": active_providers,
        "raw_max_abs_diff": float(abs_diff.max()),
        "raw_mean_abs_diff": float(abs_diff.mean()),
        "obj_cls_max_abs_diff": float(np.abs(pt_out[..., 4:] - ort_out[..., 4:]).max()),
        "postprocess_det_count_pt": int(len(pt_det)) if pt_det is not None else 0,
        "postprocess_det_count_ort": int(len(ort_det)) if ort_det is not None else 0,
        "postprocess_max_abs_diff": det_diff,
        "latency": per_batch,
    }


def main() -> None:
    exp, model = _load_model()
    img_bgr = cv2.imread(str(IMG_PATH))
    assert img_bgr is not None, f"Missing image: {IMG_PATH}"

    configs = [
        ("baseline_b1_fp32", 1, False, False),
        ("b1_fp16_cl", 1, True, True),
        ("b16_fp32", 16, False, False),
        ("b16_fp16", 16, True, False),
        ("b16_fp16_cl", 16, True, True),
    ]
    pytorch_runs = {}
    for tag, b, fp16, cl in configs:
        pytorch_runs[tag] = _bench_pytorch(model, img_bgr, exp, b, fp16, cl)
        r = pytorch_runs[tag]
        print(f"{tag:18s} | fwd {r['gpu_fwd_median_ms']:6.2f} ms ({r['gpu_fwd_img_s']:7.1f} img/s) | "
              f"pre {r['cpu_preproc_median_ms']:5.2f} ms | nms {r['cpu_nms_median_ms']:5.2f} ms | "
              f"e2e {r['e2e_median_ms']:6.2f} ms ({r['e2e_img_s']:7.1f} img/s)", flush=True)

    ort_res = _bench_ort(model, img_bgr, exp)
    print(f"ORT {ort_res['providers'][0]} | b1: {ort_res['latency']['1']['median_ms']} ms ({ort_res['latency']['1']['img_s']} img/s) | "
          f"b16: {ort_res['latency']['16']['median_ms']} ms ({ort_res['latency']['16']['img_s']} img/s) | "
          f"det_diff: {ort_res['postprocess_max_abs_diff']:.6f} | obj_cls_diff: {ort_res['obj_cls_max_abs_diff']:.6f}")

    out = {
        "gpu": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "onnxruntime": ort.__version__,
        "input_size": list(INPUT_SIZE),
        "pytorch": pytorch_runs,
        "onnxruntime_gpu": ort_res,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
