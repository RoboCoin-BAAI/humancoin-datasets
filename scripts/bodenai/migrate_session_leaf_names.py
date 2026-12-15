"""Disabled unsafe rename of already-uploaded BodenAI leaves.

This entry point used to copy whatever bytes currently sit on each old leaf.
When several sessions shared one ``episode_0000000_N`` object, every new
session name received the last writer's data. Use
``scripts/bodenai/classify_and_migrate_safe.py`` instead.

That is not a race with the live pipeline. Rename only reads sessions whose
upload is already done. The pipeline uploads sessions that are not done, and
each new leaf includes that session id, so the two jobs do not write the same
path.
"""

from __future__ import annotations

import argparse
import sys


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args(argv)
    print(
        "Refusing to migrate. This script copies the object currently stored "
        "on each old leaf, so sessions that overwrote one shared "
        "episode_0000000_N path would all receive the last writer's bytes. "
        "Use scripts/bodenai/classify_and_migrate_safe.py --migrate-safe.",
        file=sys.stderr,
    )
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
