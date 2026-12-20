"""Run after installing requirements; tests actual inference on CPU/GPU."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mhd_detr import MHDDETR
from mhd_detr.model import ROOT

def main():
    import torch
    torch.set_num_threads(2)
    mode = sys.argv[1] if len(sys.argv) > 1 else "full"
    if mode == "full":
        detector = MHDDETR(ROOT / "configs/models/MHD-DETR.yaml")
        assert all(detector.components.values()), detector.components
    elif mode == "checkpoint":
        detector = MHDDETR(ROOT / "weights/MDANet-ablation-original.pt")
        assert detector.components == {"MDANet/RMT": True, "HiLo-AIFI": False, "DRFD": False}
    else:
        raise ValueError("Expected full or checkpoint")
    net = detector.model.eval().float()
    with torch.inference_mode():
        result = net(torch.zeros(1, 3, 640, 640))
    out = result[0] if isinstance(result, (tuple, list)) else result
    assert out.ndim == 3 and out.shape[-1] == 6, out.shape
    assert torch.isfinite(out).all(), "Non-finite predictions"
    print(f"{mode} runtime smoke test passed; output shape: {tuple(out.shape)}")

if __name__ == "__main__":
    main()
