"""Run one experiment stage from the repository root."""
import sys
import pandas as pd
from train import Path, yaml, tracking, run, accuracy

stage=sys.argv[1]
base=yaml.safe_load(Path("configs/base.yaml").read_text())
tracking()
if stage=="checks":
    assert accuracy([1,2,3,4],[1,2,3,3])==.75
    try:
        run(dict(base,lr=-1),"debug")
    except ValueError as err:
        assert "lr" in str(err)
    else:
        raise AssertionError("Invalid learning rate accepted")
    marker=Path("dirty_check.py")
    marker.touch(exist_ok=False)
    if marker.exists():
        try:
            run(base,"debug")
        except RuntimeError as err:
            assert "Uncommitted" in str(err)
        else:
            raise AssertionError("Dirty tree accepted")
        finally:
            marker.unlink()
elif stage=="base":
    folders=[]
    for seed in [0,0,1,2,3,4,5]:
        before=set(Path("runs").glob("*"))
        run(dict(base,seed=seed),"repeat" if seed==0 else "base_seeds")
        folders.append((set(Path("runs").glob("*"))-before).pop())
        if len(folders) in (2,3):
            same=seed==0
            assert ((folders[0]/"predictions.csv").read_bytes()==(folders[-1]/"predictions.csv").read_bytes())==same
            histories=[pd.read_csv(f/"history.csv").drop(columns="seconds") for f in [folders[0],folders[-1]]]
            assert histories[0].equals(histories[1])==same
elif stage=="final":
    best=yaml.safe_load(Path("configs/best.yaml").read_text())
    for seed in range(101,106):
        for label,config in [("base",base),("best",best)]:
            run(dict(config,seed=seed),"final_"+label,test=True)
else:
    raise ValueError(stage)


