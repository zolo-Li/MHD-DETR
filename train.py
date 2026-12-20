"""Convenience entry point for MHD-DETR train."""
import sys
from mhd_detr.cli import main

if __name__ == "__main__":
    main(["train", *sys.argv[1:]])
