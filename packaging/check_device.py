"""Compare SpotCNN on a requested accelerator with CPU, without a display."""

import argparse
from collections import Counter
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from mar_spots import learning
from mar_spots.cli import detect_drx
from mar_spots.drx import DrxFile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("device", choices=("mps",))
    device = parser.parse_args().device
    if not torch.backends.mps.is_available():
        raise SystemExit("MPS недоступен в этом окружении.")
    assets = Path(learning.__file__).parent
    models = {name: learning.load_model(assets / "spotcnn.pt", name) for name in ("cpu", device)}
    for name, model in models.items():
        if next(model.parameters()).device.type != name:
            raise SystemExit(f"Модель не загружена на {name}")
    with TemporaryDirectory() as folder:
        for ranking in learning.RANKINGS:
            results = {}
            for backend, model in models.items():
                output = Path(folder) / f"{backend}-{ranking}.drx"
                predict = partial(learning.predict, model, limit=25, min_score=0.9, ranking=ranking)
                detect_drx(assets / "example.mar2300", output, (0, 0), predict)
                results[backend] = Counter(DrxFile.read(output).reflections)
            cpu, gpu = results["cpu"], results[device]
            if cpu.total() != 13 or gpu != cpu:
                raise SystemExit(f"{ranking} — CPU {cpu.total()}, {device} {gpu.total()}, "
                                 f"совпало {(cpu & gpu).total()} из 13 ожидаемых отражений")
            print(f"{ranking} — все 13 отражений на {device} и CPU совпали")


if __name__ == "__main__":
    main()
