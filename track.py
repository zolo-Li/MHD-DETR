"""Convenience entry point for MHD-DETR track."""
import sys
from mhd_detr.cli import main

if __name__ == "__main__":
    main(["track", *sys.argv[1:]])
