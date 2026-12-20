"""Public MHD-DETR API. The local RT-DETR runtime is intentionally retained."""
from pathlib import Path
import os
import sys
import warnings

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = ROOT / "configs/models/MHD-DETR.yaml"


def _backend():
    vendor = ROOT / "third_party"
    current = sys.modules.get("ultralytics")
    if current is not None:
        origin = Path(current.__file__).resolve()
        if vendor not in origin.parents:
            raise RuntimeError("A different Ultralytics package is already imported; use a fresh Python process.")
    for p in (str(ROOT), str(vendor)):
        if p not in sys.path:
            sys.path.insert(0, p)
    # Inherit import paths if the legacy trainer launches worker processes.
    os.environ["PYTHONPATH"] = os.pathsep.join(
        [str(vendor), str(ROOT), os.environ.get("PYTHONPATH", "")]
    ).rstrip(os.pathsep)
    os.environ.setdefault("YOLO_AUTOINSTALL", "false")
    from ultralytics import RTDETR
    return RTDETR


class MHDDETR:
    """Create a model from a research YAML or load a trusted local checkpoint.

    A checkpoint determines its architecture; loading it does not add modules
    from a different configuration. Only use .pt files from trusted sources.
    """

    def __init__(self, model=DEFAULT_MODEL):
        model = Path(model).expanduser().resolve()
        if not model.is_file():
            raise FileNotFoundError(model)
        self._engine = _backend()(str(model))
        names = {type(layer).__name__ for layer in self._engine.model.modules()}
        self.components = {
            "MDANet/RMT": "VisRetNet" in names,
            "HiLo-AIFI": "TransformerEncoderLayer_HiLo" in names,
            "DRFD": "DRFD" in names,
        }
        if not all(self.components.values()):
            warnings.warn(
                f"Loaded graph is not the full MHD-DETR variant: {self.components}. "
                "Use it only as the indicated baseline/ablation.",
                stacklevel=2,
            )

    @property
    def model(self):
        return self._engine.model

    def info(self, **kwargs):
        print("Architecture components:", self.components)
        return self._engine.info(**kwargs)

    def train(self, **kwargs):
        return self._engine.train(**kwargs)

    def val(self, **kwargs):
        return self._engine.val(**kwargs)

    def predict(self, source, **kwargs):
        return self._engine.predict(source=str(source), **kwargs)

    def track(self, source, **kwargs):
        return self._engine.track(source=str(source), **kwargs)
