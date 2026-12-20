"""Measure fused/unfused network forward latency (excludes video decoding and postprocessing)."""
import argparse
import sys
import time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mhd_detr import MHDDETR

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--weights", required=True)
    p.add_argument("--device", default="cpu")
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--batch", type=int, default=1)
    p.add_argument("--warmup", type=int, default=50)
    p.add_argument("--iters", type=int, default=200)
    p.add_argument("--half", action="store_true")
    p.add_argument("--fuse", action="store_true")
    a = p.parse_args()
    import torch
    import numpy as np
    device = torch.device("cuda:0" if a.device == "0" else a.device)
    net = MHDDETR(a.weights).model.to(device).eval()
    if a.fuse:
        net.fuse()
    if a.half and device.type != "cuda":
        p.error("--half requires CUDA")
    if a.half:
        net.half()
    x = torch.randn(a.batch, 3, a.imgsz, a.imgsz, device=device,
                    dtype=torch.float16 if a.half else torch.float32)
    def sync():
        if device.type == "cuda":
            torch.cuda.synchronize(device)
    with torch.inference_mode():
        for _ in range(a.warmup):
            net(x)
        times = []
        for _ in range(a.iters):
            sync()
            start = time.perf_counter()
            net(x)
            sync()
            times.append((time.perf_counter() - start) * 1000)
    latency = float(np.mean(times))
    print(f"Batch latency: {latency:.3f} ± {np.std(times):.3f} ms")
    print(f"Throughput: {1000*a.batch/latency:.2f} images/s; batch={a.batch}")
    print(f"Params: {sum(p.numel() for p in net.parameters())/1e6:.3f} M")
    print(f"Checkpoint size: {Path(a.weights).stat().st_size/1024**2:.2f} MiB")

if __name__ == "__main__":
    main()
