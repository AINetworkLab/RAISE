#!/usr/bin/env sh
set -eu
cd "$(dirname "$0")/.."
exec "${PYTHON:-python}" main.py --config configs/fashion_mnist.yaml "$@"
