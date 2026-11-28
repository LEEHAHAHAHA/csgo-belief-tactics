#!/usr/bin/env bash
# Install the non-torch dependencies from the local wheel cache (offline, no torch re-install).
set -e
W="$(cd "$(dirname "${BASH_SOURCE[0]}")/../wheels" && pwd)"
pip install --no-deps --no-index "$W"/lightgbm-*.whl "$W"/xgboost_cpu-*.whl "$W"/orjson-*.whl \
    "$W"/shapely-*.whl "$W"/textdistance-*.whl "$W"/imageio-*.whl "$W"/awpy-1.3.1-*.whl
python3 -c "import torch, lightgbm, xgboost, awpy; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), '| lightgbm', lightgbm.__version__, '| xgboost', xgboost.__version__)"
