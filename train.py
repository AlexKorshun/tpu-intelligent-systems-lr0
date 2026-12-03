import argparse
import csv
import json
import platform
import random
import subprocess
import time
import traceback
import uuid
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

import mlflow
import numpy as np
import optuna
import pandas as pd
import torch
import yaml
from sklearn.datasets import load_digits
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from prepare_data import digest

def now():
    return datetime.now(timezone.utc).isoformat()

def save(path, data):
    path.write_text(json.dumps(data, indent=2), encoding="utf8")

def tracking():
    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment("lr0")

def accuracy(truth, predicted):
    return float(np.mean(np.asarray(truth) == np.asarray(predicted)))

def run(c, series, test=False, trial=None):
    if c["lr"] <= 0:
        raise ValueError("lr must be positive")
    if subprocess.check_output(["git","status","--porcelain"]).strip():
        raise RuntimeError("Uncommitted files: final run blocked")
    sha = digest("data/split.json")
    assert sha == json.loads(Path("data/manifest.json").read_text())["sha256"]
    seed = c["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(c["num_threads"])
    torch.use_deterministic_algorithms(True)
    ids = json.loads(Path("data/split.json").read_text())
    X, y = load_digits(return_X_y=True)
    X = torch.tensor(X / 16, dtype=torch.float32)
    y = torch.tensor(y, dtype=torch.long)
    batches = DataLoader(TensorDataset(X[ids["train"]], y[ids["train"]]), batch_size=c["batch_size"],
                         shuffle=True, generator=torch.Generator().manual_seed(seed), num_workers=0)
    layers = []
    width = 64
    for _ in range(c["n_layers"]):
        layers.extend([nn.Linear(width,c["hidden"]), nn.ReLU(), nn.Dropout(c["dropout"])])
        width = c["hidden"]
    model = nn.Sequential(*layers, nn.Linear(width,10))
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=c["lr"], weight_decay=c["weight_decay"])
    name = uuid.uuid4().hex
    folder = Path("runs") / name
    folder.mkdir(parents=True)
    (folder/"config.yaml").write_text(yaml.safe_dump(dict(c, eval_test=test)))
    commit = subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()
    meta = dict(run_id=name, series=series, status="running", start=now(), commit=commit, seed=seed,
                versions={k:version(k) for k in ["torch","scikit-learn","optuna","mlflow-skinny"]},
                python=platform.python_version(), device="cpu", num_threads=c["num_threads"], split_sha256=sha)
    save(folder/"metadata.json",meta)
    with mlflow.start_run(run_name=series,nested=trial is not None):
        mlflow.set_tags(dict(series=series,commit=commit,seed=seed,model="MLP",work="lr0"))
        mlflow.log_params(c)
        if trial is not None:
            mlflow.set_tag("trial",trial.number)
        try:
            with (folder/"history.csv").open("w",newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(["epoch","train_loss","val_loss","val_acc","seconds"])
                for epoch in range(1,c["epochs"]+1):
                    start = time.perf_counter()
                    model.train()
                    total = 0.
                    for features, labels in batches:
                        optimizer.zero_grad()
                        loss = loss_fn(model(features),labels)
                        loss.backward()
                        optimizer.step()
                        total += loss.item()*len(labels)
                    model.eval()
                    with torch.no_grad():
                        logits = model(X[ids["val"]])
                        val_loss = loss_fn(logits,y[ids["val"]]).item()
                        acc = accuracy(y[ids["val"]],logits.argmax(1))
                    seconds = time.perf_counter()-start
                    train_loss = total/len(ids["train"])
                    writer.writerow([epoch,train_loss,val_loss,acc,seconds])
                    stream.flush()
                    mlflow.log_metrics(dict(train_loss=train_loss,val_loss=val_loss,val_acc=acc),step=epoch)
                    if trial is not None:
                        trial.report(acc,epoch)
                        if trial.should_prune():
                            raise optuna.TrialPruned()
            with (folder/"predictions.csv").open("w",newline="") as stream, torch.no_grad():
                writer = csv.writer(stream)
                writer.writerow(["split","index","y_true","y_pred"])
                for part in (["val","test"] if test else ["val"]):
                    idx = ids[part]
                    pred = model(X[idx]).argmax(1)
                    writer.writerows(zip([part]*len(idx),idx,y[idx].tolist(),pred.tolist()))
            frame = pd.read_csv(folder/"predictions.csv")
            history = pd.read_csv(folder/"history.csv")
            metrics = {part+"_acc":accuracy(rows.y_true,rows.y_pred) for part,rows in frame.groupby("split")}
            assert np.isclose(metrics["val_acc"],acc)
            metrics.update(val_loss=history.val_loss.iloc[-1],seconds=history.seconds.sum())
            save(folder/"metrics.json",metrics)
            mlflow.log_metrics(metrics,step=c["epochs"])
            meta["status"]="completed"
            return metrics["val_acc"]
        except optuna.TrialPruned:
            meta["status"]="pruned"
            raise
        except BaseException:
            meta.update(status="failed",error=traceback.format_exc())
            raise
        finally:
            meta["end"]=now()
            save(folder/"metadata.json",meta)
            mlflow.set_tag("state",dict(completed="COMPLETE",pruned="PRUNED",failed="FAIL")[meta["status"]])
            mlflow.log_artifacts(str(folder))

if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--config",default="configs/base.yaml")
    parser.add_argument("--seed",type=int)
    parser.add_argument("--series",default="single")
    parser.add_argument("--eval-test",action="store_true")
    args=parser.parse_args()
    c=yaml.safe_load(Path(args.config).read_text())
    if args.seed is not None:
        c["seed"]=args.seed
    tracking()
    run(c,args.series,args.eval_test)

