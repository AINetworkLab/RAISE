"""Section VI-D settings. Without --run this only prints the commands."""

import argparse
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
VALUES = {
    "beta": (0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 5.0),
    "backbone": ("mobilenet_v2", "resnet18", "resnet50"),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("factor", choices=VALUES)
    parser.add_argument("--dataset", choices=["mnist", "fashion_mnist", "cifar10", "cifar100"],
                        required=True)
    parser.add_argument("--alpha", choices=["0.5", "1.0"], required=True)
    parser.add_argument("--run", action="store_true", help="Actually start the training jobs")
    parser.add_argument("--download", action="store_true", help="Allow dataset downloads")
    args = parser.parse_args()
    for value in VALUES[args.factor]:
        command = [sys.executable, "main.py", "--config", f"configs/{args.dataset}.yaml",
                   "--set", f"alpha={args.alpha}", f"{args.factor}={value}"]
        if args.download:
            command.append("--download")
        print(subprocess.list2cmdline(command), flush=True)
        if args.run:
            subprocess.run(command, cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
