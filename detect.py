"""Convenience entry point for MHD-DETR predict."""
import sys
from mhd_detr.cli import main

if __name__ == "__main__":
    main(["predict", *sys.argv[1:]])
