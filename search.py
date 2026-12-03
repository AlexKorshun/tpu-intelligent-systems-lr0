import argparse
from train import Path, yaml, optuna, mlflow, tracking, run

def objective(trial):
    config=yaml.safe_load(Path("configs/base.yaml").read_text())
    for key, (kind,*args) in yaml.safe_load(Path("configs/search.yaml").read_text()).items():
        if kind=="categorical":
            config[key]=trial.suggest_categorical(key,args[0])
        else:
            suggest=getattr(trial,"suggest_"+kind)
            config[key]=suggest(key,args[0],args[1],log=args[2])
    return run(config,"search",trial=trial)

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--until",type=int,default=40)
    target=parser.parse_args().until
    tracking()
    study=optuna.create_study(study_name="lr0_search",storage="sqlite:///optuna.db",direction="maximize",
        load_if_exists=True,sampler=optuna.samplers.TPESampler(seed=42),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=5,n_warmup_steps=5))
    with mlflow.start_run(run_name="lr0_search"):
        study.optimize(objective,n_trials=max(0,target-len(study.trials)))
    if len(study.trials)==40:
        config=yaml.safe_load(Path("configs/base.yaml").read_text())
        config.update(study.best_params)
        Path("configs/best.yaml").write_text(yaml.safe_dump(config))

