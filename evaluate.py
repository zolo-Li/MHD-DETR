"""Convenience entry point for MHD-DETR val."""
import sys
from mhd_detr.cli import main

if __name__ == "__main__":
    main(["val", *sys.argv[1:]])
