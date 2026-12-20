"""Inspect serialized architecture references without executing checkpoint pickle."""
import hashlib
import pickletools
import zipfile
from pathlib import Path


def inspect_checkpoint(path):
    path = Path(path)
    with zipfile.ZipFile(path) as archive:
        member = next((n for n in archive.namelist() if n.endswith('/data.pkl')), None)
        if member is None:
            raise ValueError("No PyTorch data.pkl found in checkpoint")
        if archive.getinfo(member).file_size > 32 * 1024 * 1024:
            raise ValueError("Checkpoint metadata exceeds inspection limit")
        ops = list(pickletools.genops(archive.read(member)))
    refs = sorted({arg for op, arg, _ in ops if op.name == 'GLOBAL'})
    strings = sorted({arg for op, arg, _ in ops if isinstance(arg, str)
                      and arg.endswith('.yaml') and ('rtdetr' in arg.lower() or 'mhd' in arg.lower())})
    classes = {r.split()[-1] for r in refs}
    return {
        "file": str(path),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "serialized_config_paths": strings,
        "architecture_references": {
            "MDANet/RMT": "VisRetNet" in classes,
            "HiLo-AIFI": "TransformerEncoderLayer_HiLo" in classes,
            "DRFD": "DRFD" in classes,
            "AIFI": "AIFI" in classes,
            "RTDETRDecoder": "RTDETRDecoder" in classes,
        },
        "note": "Static GLOBAL references only; no weights loaded or numerical inference performed.",
    }
