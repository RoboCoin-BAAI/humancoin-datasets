"""Upload annotated Zhangyudongli episodes grouped for GPU processing."""

from humancoin_datasets.download_data.zhangyudongli.inventory import SOURCE
from humancoin_datasets.upload_data.jingdong.run import main as upload_batch


def main(argv=None):
    return upload_batch(
        argv,
        episode_pattern=r"[0-9]+",
        source_prefix=SOURCE,
        exclude=("annotation/argus", "vio", "vio_zupt", "vio_raw", "vio_raw_zupt"),
    )


if __name__ == "__main__":
    raise SystemExit(main())
