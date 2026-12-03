"""Rebuild report.pdf and its figures directly from experimental records."""
from pathlib import Path
import json
import textwrap
import numpy as np
import pandas as pd
import optuna
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import mlflow
from train import tracking

rows={}
for folder in Path("runs").iterdir():
    meta=json.loads((folder/"metadata.json").read_text())
    rows.setdefault((meta["series"],meta["seed"]),[]).append(folder)

def predictions(series,seed,part):
    folder,=rows[series,seed]
    frame=pd.read_csv(folder/"predictions.csv").query("split==@part").set_index("index")
    assert len(frame)==360 and frame.index.is_unique
    return frame

def compare(a,b):
    b=b.loc[a.index]
    assert (a.y_true==b.y_true).all()
    left=a.y_pred==a.y_true
    right=b.y_pred==b.y_true
    return (int(right.sum())-int(left.sum()))*100/len(left), int((~left & right).sum()), int((left & ~right).sum())

study=optuna.load_study(study_name="lr0_search",storage="sqlite:///optuna.db")
trials=study.trials_dataframe()
base=[]
for seed in range(1,6):
    frame=predictions("base_seeds",seed,"val")
    history=pd.read_csv(rows["base_seeds",seed][0]/"history.csv")
    base.append([(frame.y_true==frame.y_pred).mean()*100,history.seconds.sum()])
acc=np.array(base)[:,0]
spread=(round(max(acc)*3.6)-round(min(acc)*3.6))*100/360
paired=[]
for seed in range(101,106):
    results=[compare(predictions("final_base",seed,p),predictions("final_best",seed,p)) for p in ["val","test"]]
    paired.append([results[0][0],*results[1]])
d=pd.DataFrame(paired,columns=["val","test","fixed","lost"])
def mean_best(part):
    scores=[]
    for seed in range(101,106):
        f=predictions("final_best",seed,part)
        scores.append((f.y_true==f.y_pred).mean()*100)
    return np.mean(scores)

ink="#17354a"
plt.rcParams.update({"font.family":"DejaVu Sans","pdf.fonttype":42})
def page(n,title):
    fig=plt.figure(figsize=(8.27,11.69))
    fig.text(.09,.95,"ТОМСКИЙ ПОЛИТЕХНИЧЕСКИЙ УНИВЕРСИТЕТ",size=10,color=ink)
    fig.text(.09,.92,"Интеллектуальные системы  /  Лабораторная работа 0",size=10)
    fig.text(.09,.86,title,size=20,weight="bold",color=ink)
    fig.text(.09,.045,"Коршунов Александр   ·   8ВМ63   ·   Томск, 2026",size=9)
    fig.text(.89,.045,str(n),size=9)
    return fig

def para(y,s):
    fig.text(.09,y,"\n".join(textwrap.wrap(s,83)),size=10.4,va="top",linespacing=1.48)
def heading(y,s):
    fig.text(.09,y,s,size=13,weight="bold",color=ink)
def table(y,h,cols,data):
    ax=fig.add_axes([.09,y,.82,h])
    ax.axis("off")
    t=ax.table(cellText=data,colLabels=cols,cellLoc="center",bbox=[0,0,1,1])
    t.auto_set_font_size(False)
    t.set_fontsize(10)
    for (r,c),cell in t.get_celld().items():
        cell.set_edgecolor("#c8d4db")
        if r==0: cell.set_facecolor("#dfebef")

with PdfPages("LR0-report.pdf") as pdf:
    fig=page(1,"Подбор гиперпараметров MLP")
    para(.815,"Превышает ли выигрыш от настройки сети разброс точности при смене seed обучения? До запусков прогнозировался размах 0,5–1,5 п.п., выигрыш лучшего trial на val в 1–3 п.п. и положительная медиана выигрыша на test.")
    heading(.70,"Данные и схема опыта")
    para(.68,"Все 1797 изображений цифр из sklearn.load_digits разделены стратифицированно при split_seed = 0. На обучение отведено 1077 изображений, на валидацию и тест — по 360. Каждый из 64 пикселей делится на 16. Индексы и SHA-256 разбиения сохранены в data/.")
    para(.575,"База: один скрытый слой из 64 нейронов с ReLU, без dropout. Adam минимизирует кросс-энтропию при lr = 0,001, batch = 64 и weight_decay = 0. Все модели обучались 30 эпох на CPU в один поток, кроме досрочно остановленных попыток поиска.")
    heading(.455,"Таблица 1. Базовая серия base_seeds")
    table(.255,.18,["Seed","Val, верно / 360","Точность, %","Время, с"],[[s,round(a*3.6),f"{a:.2f}",f"{t:.2f}"] for s,(a,t) in enumerate(base,1)])
    _,gain,loss=compare(predictions("base_seeds",1,"val"),predictions("base_seeds",2,"val"))
    para(.235,f"Минимум / медиана / максимум: {min(acc):.2f} / {np.median(acc):.2f} / {max(acc):.2f} %. Размах {spread:.2f} п.п. При переходе от seed 1 к 2 исправлено {gain}, испорчено {loss} ответов. Время включает обучение и валидацию по эпохам, исключает запись в журналы.")
    para(.125,"Два запуска с seed 0 дали одинаковые предсказания и метрики каждой эпохи. Столбец фактической длительности различается, поэтому полные history.csv различны.")
    pdf.savefig(fig);plt.close(fig)
    fig=page(2,"Поиск на валидационной выборке")
    duration = trials.duration.dt.total_seconds().sum()
    counts=trials.state.value_counts()
    epochs=sum(len(t.intermediate_values) for t in study.trials)
    saved=0
    for folder in rows["search",0]:
        h=pd.read_csv(folder/"history.csv")
        saved+=(30-len(h))*h.seconds.mean()
    para(.81,f"TPE (seed 42) предложил 40 конфигураций последовательно. После 10 попыток поиск продолжен из SQLite. MedianPruner: 5 стартовых trial и 5 шагов прогрева. COMPLETE — {counts.get('COMPLETE',0)}, PRUNED — {counts.get('PRUNED',0)}, FAIL — {counts.get('FAIL',0)}. Выполнено {epochs} из 1200 эпох, пропущено {1200-epochs}. Суммарная длительность trial по Optuna — {duration:.1f} с без паузы между процессами. Оценка экономии — {saved:.1f} с: для каждой остановленной попытки число пропущенных эпох умножено на её среднее время эпохи.")
    ax=fig.add_axes([.15,.42,.73,.20])
    full=trials[trials.state=="COMPLETE"]
    cut=trials[trials.state=="PRUNED"]
    ax.scatter(full.number,full.value*100,label="30 эпох",s=17)
    ax.scatter(cut.number,cut.value*100,marker="x",label="При остановке",s=20)
    ax.step(full.number,full.value.cummax()*100,where="post",label="Лучший завершённый")
    ax.set(xlabel="Номер trial",ylabel="Точность val, %",title="Рис. 1. Ход поиска (360 изображений val)")
    ax.legend(fontsize=8)
    imp=optuna.importance.get_param_importances(study,evaluator=optuna.importance.FanovaImportanceEvaluator(seed=42))
    ax=fig.add_axes([.25,.12,.63,.18])
    ax.barh(list(imp)[::-1],list(imp.values())[::-1])
    ax.set(xlabel="Доля важности",title="Рис. 2. Важность параметров по fANOVA")
    a=predictions("base_seeds",1,"val")
    b=predictions("base_seeds",2,"val").loc[a.index]
    changed=a.index[(a.y_pred!=b.y_pred) & (b.y_pred==b.y_true)]
    if len(changed):
        i=changed[0]
        fig.text(.09,.07,f"Пример val, индекс {i}: цифра {a.at[i,'y_true']}, seed 1 дал {a.at[i,'y_pred']}, seed 2 дал {b.at[i,'y_pred']}.",fontsize=9)
    pdf.savefig(fig);fig.savefig("search_figures.png",dpi=140);plt.close(fig)
    fig=page(3,"Сравнение на новых seed")
    b=study.best_params
    para(.81,f"Trial №{study.best_trial.number}: {b['n_layers']} скрытых слоёв ширины {b['hidden']}, dropout {b['dropout']:.4g}, lr {b['lr']:.4g}, weight_decay {b['weight_decay']:.4g}, batch {b['batch_size']}. Поиск и выбор завершены до использования test. В таблице приведена разность точностей «лучшая минус базовая» при одинаковом seed.")
    heading(.69,"Таблица 2. Серии final_base и final_best")
    table(.48,.19,["Seed","Δval, п.п.","Δtest, п.п.","Исправлено","Испорчено"],[[101+i,f"{r.val:+.2f}",f"{r.test:+.2f}",int(r.fixed),int(r.lost)] for i,r in d.iterrows()])
    para(.46,f"По 360 изображений в каждой части. Медиана Δval {d.val.median():+.2f} п.п. (от {d.val.min():+.2f} до {d.val.max():+.2f}), Δtest {d.test.median():+.2f} п.п. (от {d.test.min():+.2f} до {d.test.max():+.2f}). Исправлено {d.fixed.sum()} и испорчено {d.lost.sum()} из 1800 пар ответов на тех же 360 изображениях.")
    para(.36,f"Лучший trial на val дал {study.best_value*100:.2f} % (прирост к медиане базы {study.best_value*100-np.median(acc):+.2f} п.п.). На новых seed средние точности лучшей модели составили {mean_best('val'):.2f} % на val и {mean_best('test'):.2f} % на test. Максимум по 40 попыткам подвержен смещению отбора. При переносе меняются seed и состав оцениваемых изображений.")
    heading(.235,"Вывод и проверка")
    para(.215,f"В {sum(d.test>spread)} из 5 пар выигрыш на test превысил базовый размах {spread:.2f} п.п. "+("Критерий устойчивости выполнен. Прогноз о хотя бы одной прибавке ниже размаха не подтвердился." if all(d.test>spread) else "Критерий устойчивого улучшения по заданию не выполнен.")+" Вывод ограничен одним разбиением и пятью повторами.")
    para(.125,"ИИ подготовил код, прогноз, графики и текст. Проверены пример точности 3/4, пересчёт по CSV, смена seed, отклонение отрицательного lr и запуск из изменённого дерева Git.")
    pdf.savefig(fig);plt.close(fig)
tracking()
with mlflow.start_run(run_name="report"):
    mlflow.log_artifact("search_figures.png")
mlflow.search_runs(experiment_names=["lr0"]).to_csv("mlflow_runs.csv",index=False)



