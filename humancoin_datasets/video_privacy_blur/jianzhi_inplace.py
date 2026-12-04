"""Compatibility entry; use video_privacy_blur.base for new workflows."""
from .base import main

if __name__ == "__main__":
    raise SystemExit(main())
