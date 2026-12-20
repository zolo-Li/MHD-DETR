"""Checks that do not require PyTorch or a GPU."""
import ast
import unittest
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import yaml
from mhd_detr.checkpoint import inspect_checkpoint
from mhd_detr.model import ROOT


class TestPackage(unittest.TestCase):
    def test_configs(self):
        supported = {"Conv", "ConvNormLayer", "RepC3", "DRFD", "AIFI",
                     "TransformerEncoderLayer_HiLo", "Concat", "Blocks",
                     "RTDETRDecoder", "RMT_T", "RMT_S", "RMT_B", "RMT_L",
                     "nn.Upsample", "nn.MaxPool2d"}
        for p in (ROOT / "configs/models").rglob("*.yaml"):
            with self.subTest(config=p.name):
                d = yaml.safe_load(p.read_text(encoding="utf-8"))
                layers = d["backbone"] + d["head"]
                self.assertTrue(all(row[2] in supported for row in layers))
                self.assertEqual(layers[-1][2], "RTDETRDecoder")
                # RMT contributes four feature scales with a leading padded index.
                offset = 4 if layers[0][2].startswith("RMT_") else 0
                for i, (sources, _, _, _) in enumerate(layers):
                    sources = [sources] if isinstance(sources, int) else sources
                    self.assertTrue(all(-i-offset <= f < i+offset or f == -1 for f in sources))

    def test_full_graph(self):
        d = yaml.safe_load((ROOT / "configs/models/MHD-DETR.yaml").read_text())
        modules = [r[2] for r in d["backbone"] + d["head"]]
        self.assertIn("RMT_T", modules)
        self.assertIn("TransformerEncoderLayer_HiLo", modules)
        self.assertEqual(modules.count("DRFD"), 2)
        self.assertEqual(d["hilo_alpha"], 0.5)
        alt = yaml.safe_load((ROOT / "configs/models/MHD-DETR-alpha09.yaml").read_text())
        self.assertEqual(alt.pop("hilo_alpha"), 0.9)
        d.pop("hilo_alpha")
        self.assertEqual(d, alt)

    def test_supplied_checkpoint(self):
        result = inspect_checkpoint(ROOT / "weights/MDANet-ablation-original.pt")
        self.assertEqual(result["sha256"], "3654db9370d837fbd50559b447cb3a3767430ebe88dc7a04ad3497166e167f1b")
        self.assertEqual(result["architecture_references"], {
            "MDANet/RMT": True, "HiLo-AIFI": False, "DRFD": False,
            "AIFI": True, "RTDETRDecoder": True,
        })

    def test_python_syntax(self):
        for p in ROOT.rglob("*.py"):
            ast.parse(p.read_text(encoding="utf-8-sig"), filename=str(p))


if __name__ == "__main__":
    unittest.main()
