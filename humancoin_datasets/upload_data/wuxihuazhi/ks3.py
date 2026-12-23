"""Wuxihuazhi KS3 client with a private checkpoint directory for every cp."""
from contextlib import contextmanager
from pathlib import Path
import tempfile

from humancoin_datasets.upload_data.ks3 import KS3


class WuxihuazhiKS3(KS3):
    """Keep concurrent wuxihuazhi transfers from sharing ks3util checkpoint files."""

    @contextmanager
    def _transfer_dirs(self):
        with tempfile.TemporaryDirectory(prefix="wuxihuazhi-ks3-") as temporary:
            root = Path(temporary)
            checkpoint, output = root / "checkpoint", root / "output"
            checkpoint.mkdir()
            output.mkdir()
            yield ["--checkpoint-dir", str(checkpoint), "--output-dir", str(output)]

    def _run(self, arguments):
        arguments = [str(value) for value in arguments]
        if "cp" not in arguments:
            return super()._run(arguments)
        with self._transfer_dirs() as transfer:
            return super()._run([*arguments, *transfer])
