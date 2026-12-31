"""Prepare the fixed metric network and score image directories."""

import argparse
import json
from pathlib import Path

from .metrics import image_metrics, prepare_inception


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare", help="Fetch or verify the Inception weights")
    prepare.add_argument("--weights", required=True, type=Path)
    score = commands.add_parser("score", help="Compute FID and optionally Inception Score")
    score.add_argument("--weights", required=True, type=Path)
    score.add_argument("--generated", required=True, type=Path)
    score.add_argument("--reference", required=True, type=Path)
    score.add_argument("--device", default="cpu")
    score.add_argument("--isc", action="store_true", help="Compute IS for at least ten samples")
    args = parser.parse_args()
    if args.command == "prepare":
        print(prepare_inception(args.weights))
    else:
        metrics = image_metrics(
            args.generated, args.reference, args.weights, device=args.device, isc=args.isc
        )
        print(json.dumps(metrics, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
