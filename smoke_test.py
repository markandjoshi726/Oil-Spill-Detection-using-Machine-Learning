"""Exercise the full workflow on temporary synthetic images."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
import tensorflow as tf


def main():
    rng = np.random.default_rng(101)
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        for split in ("train", "validation", "test"):
            for name, count in (("no_spill", 3), ("spill", 2)):
                folder = root / split / name
                folder.mkdir(parents=True)
                for i in range(count):
                    pixels = rng.integers(0, 256, (32, 32, 3), dtype=np.uint8)
                    tf.io.write_file(str(folder / f"{i}.png"), tf.io.encode_png(pixels))
        out = root / "run"
        subprocess.run([sys.executable, str(Path(__file__).with_name("train.py")),
                        str(root), "--epochs", "1", "--output", str(out)], check=True)
        results = json.loads((out / "test.json").read_text())
        assert results["labels"] == ["no_spill", "spill"]
        assert list(map(sum, results["matrix"])) == [3, 2]
        assert (out / "history.csv").stat().st_size
        assert (out / "model.keras").stat().st_size
        print("Synthetic pipeline check passed. Scores on random pixels are meaningless.")


if __name__ == "__main__":
    main()
