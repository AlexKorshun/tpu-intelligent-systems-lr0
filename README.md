# Воспроизводимый эксперимент по подбору гиперпараметров
ТПУ · Интеллектуальные системы · Коршунов Александр · 8ВМ63

Актуальный отчёт — LR0-report.pdf. report.pdf — первоначальная версия. Репозиторий поставляется в Git bundle с полной историей. Команда для распаковки: `git clone LR0.bundle lr0-project`. Отдельный LR0-artifacts.zip содержит каталоги запусков, SQLite Optuna, журнал MLflow в CSV и его хранилище.

## Пересчитать отчёт из сданных результатов
Использована Windows x64, Python 3.14 и CPU. Из корня клона выполните в PowerShell:
```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
Expand-Archive ..\LR0-artifacts.zip -DestinationPath .
.\.venv\Scripts\python make_report.py
```
Скрипт читает predictions.csv, history.csv и optuna.db. Повторный рендер PDF может менять служебную дату файла. В исходной машине путь артефактов MLflow привязан к рабочему каталогу. Переносимая копия первичных файлов лежит в runs/, выгрузка журнала — в mlflow_runs.csv.

## Повторить эксперименты с нуля
Используйте отдельный чистый клон без архива результатов. После установки зависимостей активируйте окружение или подставьте полный путь к его python вместо python ниже.
```powershell
python prepare_data.py
python experiment.py checks
python experiment.py base
python search.py --until 10
python search.py --until 40
git add configs/best.yaml
git diff --cached --quiet
if ($LASTEXITCODE -eq 1) { git commit -m "Select best validation configuration" }
python experiment.py final
python make_report.py
```
Сценарии base и final рассчитаны на один запуск в чистом каталоге результатов. При сбое сверяйте статусы в metadata.json. Недостающий запуск можно выполнить отдельно, например:
```powershell
python train.py --config configs/base.yaml --seed 3 --series base_seeds
python train.py --config configs/best.yaml --seed 101 --series final_best --eval-test
```
Для восстановления лучшего trial вызовите `python train.py --config configs/best.yaml --seed 0 --series replay`. Для новой попытки Optuna число уже записанных trial вычитается из заданного предела. Перезапуск процесса пересоздаёт генератор TPE, поэтому для сопоставления соблюдайте границу после 10 попыток. Полный коммит, версии и SHA-256 разбиения находятся в metadata.json каждого запуска. SHA-256 считается по байтам читаемого split.json.

## Как читать результаты
Seed разбиения фиксирует состав частей, seed обучения — инициализацию весов, порядок мини-батчей и dropout. Оптимизатор Adam обновляет веса только на train. Прунер видит точность на val после эпохи. Лучший trial выбирается среди завершённых по последней эпохе. Test используется только в заключительной серии. Один ответ из 360 меняет точность на 0,278 п.п. Разность точностей пары равна (исправлено − испорчено) / 360. Полезно проверить это равенство на строке таблицы 2.


