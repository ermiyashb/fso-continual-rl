#!/usr/bin/env bash
set -euo pipefail
python3 -m pytest tests
python3 experiments/validate_turbulence.py
python3 experiments/plot_fog.py
python3 experiments/train_multi_seed.py --preset strong
