"""Download and normalize the benchmark data without fitting any transforms."""

import csv
import hashlib
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen
from zipfile import ZipFile


UCI = "https://archive.ics.uci.edu/static/public/"
CACHE = Path(__file__).resolve().parent / "cache"


@dataclass(frozen=True)
class DatasetSpec:
    source: str
    shape: tuple[int, int, int]
    files: tuple[str, ...] = ()
    target: int = -1
    drop: tuple[int, ...] = ()
    categorical: tuple[int, ...] = ()
    all_categorical: bool = False
    train_size: int | None = None
    format: str = "csv"


THYROID_NUMERIC = (0, 14, 16, 18, 20, 22, 24)
THYROID_CATEGORICAL = tuple(i for i in range(25) if i not in THYROID_NUMERIC)

DATASETS = {
    "iris": DatasetSpec(UCI + "53/iris.zip", (150, 4, 3), ("iris.data",)),
    "letter-recognit": DatasetSpec(
        UCI + "59/letter+recognition.zip", (20000, 16, 26),
        ("letter-recognition.data",), target=0, train_size=16000,
    ),
    "breast-cancer-w": DatasetSpec(
        UCI + "15/breast+cancer+wisconsin+original.zip", (699, 9, 2),
        ("breast-cancer-wisconsin.data",), drop=(0,),
    ),
    "cleve": DatasetSpec(
        UCI + "45/heart+disease.zip", (303, 13, 2), ("processed.cleveland.data",),
        categorical=(1, 2, 5, 6, 8, 10, 12),
    ),
    "glass": DatasetSpec(
        UCI + "42/glass+identification.zip", (214, 9, 6), ("glass.data",), drop=(0,),
    ),
    "splice": DatasetSpec(
        UCI + "69/molecular+biology+splice+junction+gene+sequences.zip", (3190, 60, 3),
        ("splice.data",), target=0, drop=(1,), all_categorical=True,
    ),
    "hepatitis": DatasetSpec(
        UCI + "46/hepatitis.zip", (155, 19, 2), ("hepatitis.data",),
        target=0, categorical=(*range(1, 13), 18),
    ),
    "pima-indians-di": DatasetSpec(
        "https://data.openml.org/datasets/0000/0037/dataset_37.arff", (768, 8, 2),
        format="arff",
    ),
    "hypothyroid": DatasetSpec(
        UCI + "102/thyroid+disease.zip", (3163, 25, 2), ("hypothyroid.data",),
        target=0, categorical=THYROID_CATEGORICAL,
    ),
    "sick-euthyroid": DatasetSpec(
        UCI + "102/thyroid+disease.zip", (3163, 25, 2), ("sick-euthyroid.data",),
        target=0, categorical=THYROID_CATEGORICAL,
    ),
    "audiology.stand": DatasetSpec(
        UCI + "8/audiology+standardized.zip", (226, 69, 24),
        ("audiology.standardized.data", "audiology.standardized.test"),
        drop=(69,), all_categorical=True,
    ),
    "satimage": DatasetSpec(
        UCI + "146/statlog+landsat+satellite.zip", (6435, 36, 6),
        ("sat.trn", "sat.tst"), train_size=4435, format="whitespace",
    ),
    "waveform": DatasetSpec(
        UCI + "107/data.csv", (5000, 21, 3), format="csv-with-header",
    ),
}


@dataclass(frozen=True)
class Dataset:
    X: list[list[float | str | None]]
    y: list[str]
    categorical: tuple[int, ...]
    classes: tuple[str, ...]
    source_sha256: str


def _rows(text, layout):
    lines = [line for line in text.splitlines() if line.strip()]
    if layout == "whitespace":
        return [line.split() for line in lines]
    if layout == "arff":
        marker = next(i for i, line in enumerate(lines) if line.strip().lower() == "@data")
        lines = [line for line in lines[marker + 1:] if not line.lstrip().startswith("%")]
    if layout == "csv-with-header":
        lines = lines[1:]
    return [[value.strip() for value in row] for row in csv.reader(lines)]


def load_dataset(name, cache_dir=CACHE):
    """Return typed features and labels in source order, preserving missing values."""
    spec = DATASETS[name]
    if spec.files:
        filename = spec.source.split("/")[-1]
    else:
        filename = f"{name}.{spec.source.rsplit('.', 1)[-1]}"
    path = Path(cache_dir) / filename
    if path.exists():
        payload = path.read_bytes()
    else:
        with urlopen(spec.source, timeout=30) as response:
            payload = response.read()

    if spec.files:
        with ZipFile(BytesIO(payload)) as archive:
            texts = [archive.read(member).decode("utf-8-sig") for member in spec.files]
    else:
        texts = [payload.decode("utf-8-sig")]
    categorical = tuple(range(spec.shape[1])) if spec.all_categorical else spec.categorical
    categorical_columns = set(categorical)
    X, y = [], []
    for content in texts:
        for row in _rows(content, spec.format):
            target = spec.target % len(row)
            label = row[target]
            features = [value for i, value in enumerate(row) if i != target and i not in spec.drop]
            if name == "splice":
                features = list(features[0])
            if name == "cleve":
                label = str(int(float(label) > 0))
            if len(features) != spec.shape[1] or label in ("?", ""):
                raise ValueError(f"{name}: invalid row {len(X) + 1}")
            X.append([
                None if value in ("?", "") else value if i in categorical_columns else float(value)
                for i, value in enumerate(features)
            ])
            y.append(label)

    classes = tuple(sorted(set(y)))
    if (len(X), spec.shape[1], len(classes)) != spec.shape:
        raise ValueError(f"{name}: expected {spec.shape}, got {(len(X), spec.shape[1], len(classes))}")
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=path.parent, delete=False) as temporary:
            temporary.write(payload)
        Path(temporary.name).replace(path)
    return Dataset(X, y, categorical, classes, hashlib.sha256(payload).hexdigest())
