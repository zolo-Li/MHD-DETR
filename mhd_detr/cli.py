"""Command-line interface for training, evaluation, inference and inspection."""
import argparse
import json
from pathlib import Path
from .model import ROOT, DEFAULT_MODEL, MHDDETR

PROJECT = str(ROOT / "runs")


def make_parser():
    parser = argparse.ArgumentParser(prog="mhd_detr", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    train = sub.add_parser("train", help="Train the configured RT-DETR research variant")
    train.add_argument("--model", default=str(DEFAULT_MODEL))
    train.add_argument("--data", required=True, help="Dataset YAML")
    train.add_argument("--epochs", type=int, default=200)
    train.add_argument("--batch", type=int, default=4)
    train.add_argument("--workers", type=int, default=4)
    train.add_argument("--seed", type=int, default=0)
    train.add_argument("--lr", type=float, default=1e-4)
    train.add_argument("--warmup-epochs", type=float, default=2000,
                       help="Original backend default (verify against experiment logs)")
    train.add_argument("--name", default="mhd-detr")
    train.add_argument("--project", default=PROJECT)
    val = sub.add_parser("val", help="Evaluate a trusted local checkpoint")
    val.add_argument("--weights", required=True)
    val.add_argument("--data", required=True)
    val.add_argument("--split", choices=["train", "val", "test"], default="val")
    val.add_argument("--batch", type=int, default=4)
    val.add_argument("--conf", type=float, default=0.001)
    val.add_argument("--project", default=PROJECT)
    val.add_argument("--name", default="evaluation")
    val.add_argument("--save-json", action="store_true")
    for command in ("predict", "track"):
        p = sub.add_parser(command)
        p.add_argument("--weights", required=True)
        p.add_argument("--source", required=True)
        p.add_argument("--conf", type=float, default=0.4 if command == "predict" else 0.1)
        p.add_argument("--classes", nargs="+", type=int, default=[0], help="Class IDs, default Fish only")
        p.add_argument("--project", default=PROJECT)
        p.add_argument("--name", default=command)
        if command == "track":
            p.add_argument("--tracker", default="botsort.yaml")
    for p in [train, val, sub.choices["predict"], sub.choices["track"]]:
        p.add_argument("--imgsz", type=int, default=640,
                       help="Use a multiple of 64 with HiLo window size 2")
        p.add_argument("--device", default="", help="e.g. 0 or cpu")
    inspect = sub.add_parser("inspect", help="Inspect checkpoint without unpickling")
    inspect.add_argument("--weights", required=True)
    info = sub.add_parser("info", help="Build/inspect the configured network")
    info.add_argument("--model", default=str(DEFAULT_MODEL))
    return parser


def main(argv=None):
    args = make_parser().parse_args(argv)
    if args.command == "inspect":
        from .checkpoint import inspect_checkpoint
        print(json.dumps(inspect_checkpoint(args.weights), indent=2, ensure_ascii=False))
        return
    if args.command == "info":
        MHDDETR(args.model).info(detailed=True)
        return
    if args.imgsz <= 0 or args.imgsz % 64:
        raise ValueError("imgsz must be a positive multiple of 64 for the curated architecture.")
    common = dict(imgsz=args.imgsz, device=args.device, project=args.project,
                  name=args.name, exist_ok=False)
    if args.command in ("train", "val"):
        data = Path(args.data).expanduser().resolve()
        if not data.is_file():
            raise FileNotFoundError(data)
        common["data"] = str(data)
    if args.command == "train":
        MHDDETR(args.model).train(
            **common, epochs=args.epochs, batch=args.batch, workers=args.workers,
            optimizer="AdamW", lr0=args.lr, seed=args.seed, deterministic=True,
            warmup_epochs=args.warmup_epochs, amp=False, patience=0)
    elif args.command == "val":
        metrics = MHDDETR(args.weights).val(
            **common, split=args.split, batch=args.batch, conf=args.conf,
            save_json=args.save_json, rect=False)
        print(getattr(metrics, "results_dict", metrics))
    else:
        detector = MHDDETR(args.weights)
        kwargs = dict(**common, conf=args.conf, classes=args.classes, save=True, show=False, stream=True)
        if args.command == "track":
            kwargs["tracker"] = args.tracker
        for _ in getattr(detector, args.command)(args.source, **kwargs):
            pass


if __name__ == "__main__":
    main()
