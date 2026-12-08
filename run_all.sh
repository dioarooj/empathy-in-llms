#!/usr/bin/env bash
# Full study, ~1 hour on a free Colab T4.
set -euo pipefail
python -m src.generate
python -m src.emotion_check
python -m src.judge
python -m src.analyze
