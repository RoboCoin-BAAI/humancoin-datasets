#!/usr/bin/env bash
# lerobot depends on opencv-python-headless; that package shadows cv2 and 5.1 breaks VIO.
set -euo pipefail
python -m pip uninstall -y opencv-python-headless opencv-python
python -m pip install 'opencv-python==5.0.0.93' -i https://pypi.tuna.tsinghua.edu.cn/simple
python -c "import cv2; assert cv2.__version__.startswith('5.0.0'), cv2.__version__; print('OK', cv2.__version__)"
