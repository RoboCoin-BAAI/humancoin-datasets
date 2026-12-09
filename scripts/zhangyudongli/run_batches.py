"""Process one Zhangyudongli batch or a range of batches."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from jingdong.run_batches import main


if __name__ == "__main__":
    raise SystemExit(main(Path(__file__).with_name("pipeline.py")))
