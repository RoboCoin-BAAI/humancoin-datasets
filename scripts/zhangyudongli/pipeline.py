"""Run the Zhangyudongli CPU pipeline for one batch."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from jingdong.pipeline import main


if __name__ == "__main__":
    raise SystemExit(main(dataset="zhangyudongli"))
