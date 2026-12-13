import argparse
from pathlib import Path

from neuralcarving.editing import norm


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--case", help="Must match prepared.json; defaults to output directory name"
    )
    p.add_argument(
        "--control",
        choices=["reconstruction", "masked", "unmasked", "endpoints"],
        default="masked",
    )
    return p.parse_args(argv)
