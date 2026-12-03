import hashlib
import json
from pathlib import Path
import numpy as np
import sklearn
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

if __name__ == "__main__":
    X, y = load_digits(return_X_y=True)
    rest, test = train_test_split(np.arange(len(y)), test_size=.2, stratify=y, random_state=0)
    train, val = train_test_split(rest, test_size=.25, stratify=y[rest], random_state=0)
    split = dict(train=train.tolist(), val=val.tolist(), test=test.tolist())
    assert sorted(train.tolist()+val.tolist()+test.tolist()) == list(range(1797))
    assert all(len(set(y[ids])) == 10 for ids in split.values())
    path = Path("data/split.json")
    path.write_bytes(json.dumps(split).encode())
    manifest = dict(source="sklearn.datasets.load_digits", version=sklearn.__version__,
                    selected=1797, excluded=0, selection="all", split_seed=0,
                    rule="stratified 60/20/20; test first", sizes={k:len(v) for k,v in split.items()}, sha256=digest(path))
    Path("data/manifest.json").write_text(json.dumps(manifest, indent=2))

