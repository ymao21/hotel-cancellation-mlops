# Hotel Booking Cancellation — End-to-End MLOps

Predict whether a hotel reservation will be **canceled** (`is_canceled`), so hotels can plan room
availability and demand. The project also builds an MLOps pipeline for training, deployment,
monitoring and drift detection.

Final project for ADSP 32021 Machine Learning Operations and Inference Engineering.

Team: Yining Mao, Akshaya Ganesh, Emily Xue, Dora Li

### Progress

| Part | Tools | Status |
|---|---|---|
| Data cleaning, EDA, metric | pandas, scikit-learn, matplotlib | Done |
| CI (lint and tests) | GitHub Actions, Ruff, pytest | Done |
| Pipeline orchestration | Apache Airflow | Done (data, AutoML, training, evaluation, registration) |
| AutoML | FLAML | Done |
| Experiment tracking and model registry | MLflow | Done |
| Experiments | MLflow, FLAML, Airflow | Done (split, duplicates, AutoML budget, threshold; `hotel_experiments` DAG) |
| Data versioning | DVC | Done (raw and processed data tracked; tags `data-raw`, `data-v1`, `data-v2`; see [Data versioning](#data-versioning-dvc)) |
| Deployment | FastAPI + Docker | Done (Pydantic-validated `/predict`, loads the MLflow champion) |
| Monitoring and drift detection | Evidently, Airflow, MLflow | Done (data, prediction and target drift, classification quality, 4 corrupted-batch scenarios, prediction-log check, `hotel_monitoring` DAG) |

---

## Project structure

```
├── config/config.yaml        # paths, target, leakage cols, split, features, metric, training
├── data/                     # raw + processed data (tracked by DVC, not Git)
├── dags/hotel_pipeline.py    # Airflow DAG: raw data -> registered model
├── dags/hotel_experiments.py # Airflow DAG: MLflow experiments (manual trigger)
├── dags/hotel_monitoring.py  # Airflow DAG: Evidently drift monitoring (manual trigger)
├── src/
│   ├── config.py             # load config, resolve paths
│   ├── data.py               # load -> validate -> clean -> split
│   ├── features.py           # feature lists + sklearn preprocessing pipeline
│   ├── eda.py                # EDA figures + summary for the slides
│   ├── metrics.py            # project metric (ROC-AUC primary, F1/precision/recall)
│   ├── baseline.py           # Dummy + Logistic Regression baselines
│   ├── train.py              # FLAML AutoML search + final model, logged to MLflow
│   ├── evaluate.py           # test-set evaluation, quality gate, MLflow Model Registry
│   ├── experiments.py        # split / duplicates / budget / threshold experiments in MLflow
│   ├── model_charts.py       # AutoML / model charts for the slides
│   ├── plot_style.py         # shared chart style (UChicago colors)
│   ├── labels.py             # plain-English names for columns, values, algorithms
│   ├── pipeline.py           # pipeline steps (used by the CLI and by Airflow)
│   ├── api.py                # FastAPI service: /predict, /predict/batch, /health, /model
│   └── monitoring.py         # Evidently drift checks, corrupted-batch simulation, API replay
├── tests/                    # pytest on synthetic data (no Kaggle file needed)
├── reports/                  # generated: figures/, metrics/, *_summary.md, *_report.json
├── docker/airflow.Dockerfile # Airflow image + a separate environment for src/
├── docker/api.Dockerfile     # FastAPI prediction service image
├── docker-compose.yml        # Airflow + MLflow server + API in Docker
└── .github/workflows/ci.yml  # Ruff + pytest on every push / PR
```

---

## 1. Setup (VS Code, macOS)

```bash
cd hotel-cancellation-mlops
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt
```
In VS Code, open the folder, then **Cmd+Shift+P → "Python: Select Interpreter" → `.venv`**.

## 2. Get the data

1. Kaggle → [Hotel Booking Demand](https://www.kaggle.com/competitions/hotel-booking-demand/data)
   (accept the competition rules first).
2. Download it and put the bookings CSV at **`data/raw/hotel_bookings.csv`**.
   If the file has a different name (e.g. `train.csv`), rename it or change
   `paths.raw_data` in `config/config.yaml`.
   - Kaggle CLI option: `kaggle competitions download -c hotel-booking-demand -p data/raw && unzip data/raw/*.zip -d data/raw`
3. Version it with DVC (one time, done by the repo owner):
   ```bash
   dvc init
   dvc add data/raw/hotel_bookings.csv
   git add data/raw/hotel_bookings.csv.dvc .dvc .dvcignore
   git commit -m "Track raw data with DVC"
   ```
   Teammates then run `dvc pull` (once a DVC remote is set, see `GITHUB_SETUP.md`),
   or download the CSV from Kaggle into the same path.

## 3. Run the pipeline (no Airflow)

```bash
python -m src.pipeline        # all steps, about 8 minutes (AutoML searches for 5)
```
Or one step at a time (each Airflow task runs one of these):
```bash
python -m src.pipeline --step validate   # also: clean, split, eda, baseline,
python -m src.pipeline --step automl     #       automl, train, evaluate, register
```
Results for the slides: `reports/eda_summary.md`, `reports/model_summary.md` and the
charts in `reports/figures/`. To browse the MLflow runs and the model registry:
```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5001   # http://localhost:5001
```
After the split, version the processed data:
```bash
dvc add data/processed && git add data/processed.dvc data/.gitignore && git commit -m "Data v1"
```

## 4. Run with Airflow + MLflow (Docker)

Requires [Docker Desktop](https://www.docker.com/products/docker-desktop/).
```bash
docker compose up -d --build               # first time builds the Airflow image (~5-10 min)
docker compose exec airflow cat /opt/airflow/standalone_admin_password.txt
```
- **Airflow:** http://localhost:8080, log in as `admin` with that password, then turn on
  and trigger **`hotel_cancellation_pipeline`**.
- **MLflow:** http://localhost:5001 (runs, charts, model registry). Port 5001 because
  macOS uses 5000 for AirPlay.

```
validate_raw_data → clean_data → split_train_test ─┬─ run_eda
                                                   ├─ evaluate_baseline ───────────────────┐
                                                   └─ run_automl_flaml → train_best_model ─┴→ evaluate_on_test → register_model_mlflow
```
Each task runs `python -m src.pipeline --step <name>` in a separate Python environment
inside the image, so the ML libraries never clash with Airflow's own packages. Runs logged
from Docker go to the MLflow server (Docker volume `mlflow-data`); local runs go to
`mlflow.db`.
Keep the laptop awake and plugged in during a run: if it sleeps, Docker pauses but
the 5-minute AutoML budget keeps counting, so the search gets far fewer trials.
Stop everything with `docker compose down`. (Airflow is pinned to 2.10.5; the DAGs also
work on Airflow 3.)

A second DAG, **`hotel_experiments`**, runs the experiments in `src/experiments.py`
(see [Experiments](#experiments-mlflow)). Trigger it by hand. It never touches the model
registry, so it can't change the model being served.
```
validate_raw_data → exp_split → exp_duplicates → exp_threshold → exp_budget
```
The tasks run one at a time because each FLAML search uses every CPU core. To change the
search time, use **Trigger DAG w/ config**, e.g. `{"time_budget": 60, "budgets": "60 300"}`.
The defaults (`time_budget` 120 s, budgets 60/300/900 s) take about 40 minutes. Don't run it
at the same time as the training DAG, for the same CPU reason.

**Team rule:** runs whose numbers go on the slides are triggered from Airflow, so they all
land in the same MLflow server. Use the `python -m ...` commands for quick checks while coding.

## 5. Serve predictions (FastAPI)

The API loads **`models:/hotel_cancel_model@champion`** from MLflow, so run the pipeline
(or the Airflow DAG) first so that a model is registered.

**Locally** (uses `mlflow.db` from section 3):
```bash
uvicorn src.api:app --reload --port 8000     # interactive docs: http://localhost:8000/docs
```
**In Docker** (uses the MLflow server from section 4):
```bash
docker compose up -d --build api
curl -X POST localhost:8000/model/reload     # after Airflow registers a new champion
```

| Endpoint | What it does |
|---|---|
| `GET /health` | liveness + whether a model is loaded |
| `GET /model` | model URI, registry version, decision threshold |
| `POST /predict` | one booking → `cancel_probability`, `will_cancel`, `model_version` |
| `POST /predict/batch` | `{"bookings": [...]}`, up to 1,000 |
| `POST /model/reload` | re-load the champion without restarting |

```bash
curl -s -X POST localhost:8000/predict -H 'Content-Type: application/json' -d '{
  "hotel": "City Hotel", "lead_time": 120, "arrival_date_year": 2017,
  "arrival_date_month": "July", "arrival_date_week_number": 27, "arrival_date_day_of_month": 3,
  "stays_in_weekend_nights": 1, "stays_in_week_nights": 3, "adults": 2,
  "market_segment": "Online TA", "distribution_channel": "TA/TO", "reserved_room_type": "A",
  "deposit_type": "No Deposit", "agent": 9, "customer_type": "Transient", "adr": 110.5,
  "total_of_special_requests": 1}'
# -> {"cancel_probability": <0-1>, "will_cancel": true/false, "threshold": 0.5, "model_version": "1"}
```

- **Validation (Pydantic):** the request takes the raw booking fields known *at booking time*.
  Wrong types, out-of-range values, unknown categories, impossible dates, zero guests and
  leakage columns such as `reservation_status` are rejected with **422**. If no model is
  registered yet the API still starts and `/predict` returns **503**.
- **No training/serving skew:** the API builds the model features with the same code as
  cleaning (`src.data.engineer_features`: arrival weekday, total nights, total guests, ...).
- **Prediction log:** with `PREDICTION_LOG` set (Docker: `logs/api/predictions.jsonl`), every
  request and its prediction is appended as one JSON line, ready for Evidently drift reports.

## 6. Monitoring and drift detection (Evidently)

```bash
python -m src.monitoring                       # every simulated scenario, ~3 minutes
python -m src.monitoring --scenario time unseen
```
Or trigger the **`hotel_monitoring`** DAG in Airflow (section 4). Each scenario compares a
reference dataset with a current one, as the proposal planned (clean replay of later
bookings, then corrupted batches):

| `--scenario` | Reference | Current |
|---|---|---|
| `test` | train | test, unchanged: the control, should show no drift |
| `time` | arrivals before 2017-04-01 | arrivals from 2017-04-01, clean (`monitoring.time_cutoff`) |
| `out_of_range` | arrivals before 2017-04-01 | later arrivals, half with impossible lead times (600-1,600 days) and prices (800-8,000) |
| `swapped` | arrivals before 2017-04-01 | later arrivals, half with `lead_time`<->`adr` and `market_segment`<->`distribution_channel` swapped |
| `unseen` | arrivals before 2017-04-01 | later arrivals, half with a new category (`Metasearch`, room `Z`, country `XXX`, deposit `Prepaid`) |
| `dropped` | arrivals before 2017-04-01 | later arrivals, half with one field left out (`children`, `meal`, `adr`, ...) |
| `random_values` | arrivals before 2017-04-01 | later arrivals, half with random (valid) `lead_time` and `adr` |
| `log` | arrivals before 2017-04-01 | the API prediction log: real requests (production check) |

**Two layers of defence.** Corrupted bookings first go through the API's Pydantic schema
(`src.api.Booking`), exactly as a live request would. What it rejects would get a 422.
What gets through (a new market segment, a missing field that has a default, swapped values
that are still in range) reaches the model, and only Evidently can catch it. For each
corruption the report also compares the corrupted bookings with the same bookings clean,
which isolates the columns the corruption changed from normal drift over time.

Four checks run on every scenario that has the data for them:

| Check | Column(s) | Evidently test | Alerts when |
|---|---|---|---|
| Data drift | the 29 model features | Wasserstein / Jensen-Shannon (K-S / chi-square under 1,000 rows) | half the features drift (`monitoring.drift_share`) |
| Prediction drift | `cancel_probability` from the `@champion` | Wasserstein | the prediction distribution drifts |
| Target drift | `is_canceled` | Z-test for two proportions | p < 0.05 **and** the cancel rate moves 2+ points (`min_target_rate_change`) |
| Classification quality | labels vs predictions | `ClassificationPreset` (+ PR-AUC from `src.metrics`) | ROC-AUC falls 0.05+ below the champion's CV ROC-AUC (`max_roc_auc_drop`) |

Classification quality is only scored on labelled data the champion **never trained on**.
With the default random split that is only the `test` scenario. To measure how the model holds
up on later bookings, train with the split from the proposal:
```yaml
split:
  method: time
  time_cutoff: "2017-04-01"   # same as monitoring.time_cutoff
```
Then the `time` scenario shows the drop (in our run: CV ROC-AUC 0.892 on pre-April bookings,
0.788 on post-April ones, alert), along with target drift (cancel rate 25.3% -> 34.5%).

Outputs: `reports/monitoring/drift_<scenario>.html` (Evidently drift report),
`quality_<scenario>.html` (Evidently classification report, when scored),
`reports/metrics/monitoring/<scenario>.json`, `reports/monitoring_summary.md` (one table for
the slides) and an MLflow run per scenario (filter `tags.step = 'monitoring'`).

**Validation through the deployed API** (the API from section 5 running with a champion):
```bash
python -m src.monitoring validate                          # clean test set (baseline check)
python -m src.monitoring validate --corrupt random_values  # random lead_time + adr
python -m src.monitoring validate --corrupt swapped        # lead_time<->adr, segment<->channel
```
Each sends the whole test set to `/predict/batch` (a batch the schema rejects is resent one
booking at a time), scores the **API's own predictions** against the true outcomes, and
compares them with the baseline: the evaluate step's test metrics in
`reports/metrics/model_metrics.json`. It also checks that the API serves exactly the
registered champion, and runs drift against the training data. Results go to
`reports/metrics/monitoring/validate_*.json`, the summary table, MLflow and the dashboard.
From the Docker stack, point it at the containers:
`MLFLOW_TRACKING_URI=http://localhost:5001 python -m src.monitoring validate`. The
`hotel_monitoring` DAG runs all three as `validate_api_*` tasks.

**Dashboard (Evidently UI).** Every monitoring and validation run is added to a local
Evidently workspace, `monitoring_workspace/`, with two projects: *deployed API* (ROC-AUC and
drift-score counters per scenario, plus trends) and *drift simulation*. To view it:
```bash
python -m src.monitoring dashboard          # creates the projects and panels (--reset: afresh)
evidently ui --workspace monitoring_workspace --port 8001
```
then open http://localhost:8001.

**Live demo against the API** (section 5 running, `PREDICTION_LOG` set):
```bash
python -m src.monitoring replay --source time --n 1000            # clean post-April bookings
python -m src.monitoring replay --source time --corrupt unseen    # prints 200 vs 422 counts
python -m src.monitoring --scenario log                           # drift on what the API saw
```
In the `hotel_monitoring` DAG, an alert on the prediction log triggers
`hotel_cancellation_pipeline` (retraining) when the run's `retrain_on_drift` param is true.

## 7. Tests and linting

```bash
ruff check .          # lint (ruff check . --fix to auto-fix)
pytest                # unit tests + end-to-end pipeline on synthetic data
```
GitHub Actions runs both on every push and pull request.

---

## Dataset & cleaning plan

- **Source:** Hotel Booking Demand (Antonio, Almeida & Nunes, 2019). City Hotel + Resort Hotel
  in Portugal, arrivals July 2015 – Aug 2017, ~119k bookings × 32 columns.
- **Target:** `is_canceled` (1 = canceled).

| Step | What | Why |
|---|---|---|
| 1 | Drop `reservation_status`, `reservation_status_date`, `assigned_room_type`, `required_car_parking_spaces` | **Leakage**: only known after the outcome / at check-in (none of the 7,416 bookings that requested parking were canceled) |
| 2 | `children` NaN → 0, `country` NaN → "Unknown", `agent`/`company` → `has_agent`/`has_company` flags, `meal` "Undefined" → "SC" | Missing values; agent/company are mostly-missing IDs |
| 3 | Remove 0-guest bookings, negative `adr`, `adr` > 5000 | Impossible / extreme rows |
| 4 | Add `arrival_month_num`, `arrival_date`, `arrival_weekday`, `total_nights`, `total_guests` | Useful features |
| 5 | Drop duplicate rows (done last, so rows that only become identical in step 2 are caught too) | Duplicates in both train and test inflate the test score (set `drop_duplicates: false` to keep them) |
| 6 | Rare categories (e.g. small countries) → "infrequent" **inside the model pipeline** | Fit on train only, so there's no test leakage |

Every run writes `reports/cleaning_report.json` (rows removed per step).
**Split:** stratified 80/20 on `is_canceled`, `random_state=42` (time-based split available via `split.method: time`).

## Metric

- **Primary: ROC-AUC.** It doesn't depend on a threshold, handles the class imbalance, and is
  used to rank models (and as the AutoML objective).
- **Secondary** (at threshold 0.5, tunable): **F1, precision, recall** for the cancel class, plus
  accuracy, PR-AUC, the confusion matrix and an illustrative **cost per booking**
  (FN = missed cancellation → empty room; FP = false alarm → overbooking).
- Baselines (`reports/metrics/baseline_metrics.json`): Dummy (ROC-AUC = 0.5 floor) and
  Logistic Regression. AutoML has to beat these.

## Training: AutoML + MLflow

1. **AutoML search** (`run_automl_flaml`): FLAML compares five algorithm families
   (LightGBM, XGBoost, random forest, extra trees, L1 logistic regression) on the **train
   set only**, with 5-fold cross-validation and ROC-AUC as the objective (5-minute budget,
   `training.automl` in the config). The search is one MLflow run with a child run per
   family (best settings, CV score, number of trials).
2. **Final model** (`train_best_model`): the winning algorithm, with the settings FLAML
   found, is refit on all of train together with the preprocessing, as **one sklearn
   pipeline**. It is logged to MLflow with its input schema, so it accepts raw booking
   columns and returns `[P(not canceled), P(canceled)]`.
3. **Evaluation** (`evaluate_on_test`): ROC-AUC, F1, precision, recall and cost on the test
   set, plus a ROC curve, confusion matrix and permutation importance (charts in
   `reports/figures/model_*.png`, also attached to the MLflow run).
4. **Registry** (`register_model_mlflow`): if the model beats the logistic-regression
   baseline (quality gate), it becomes a new version of **`hotel_cancel_model`** with the
   alias **`champion`**.

Load the registered model (e.g. for the FastAPI service):
```python
import mlflow
mlflow.set_tracking_uri("sqlite:///mlflow.db")   # or "http://localhost:5001" with Docker
model = mlflow.pyfunc.load_model("models:/hotel_cancel_model@champion")
p_cancel = model.predict(bookings_df)[:, 1]      # bookings_df: the feature columns of test.csv
```

## Experiments (MLflow)

`src/experiments.py` runs comparisons on top of the pipeline. Each variant is one run in the
`hotel-cancellation` MLflow experiment, tagged `step=experiment`, `experiment=<name>` and
`variant=<name>` (MLflow UI filter: `tags.step = 'experiment' and tags.experiment = 'split'`).
Data is cleaned and split in memory, so `data/processed/`, the pipeline's metrics files and
the Model Registry are not touched.

| `--exp` | Variants | Question |
|---|---|---|
| `split` | `random` vs `time` (cutoff `split.time_cutoff`, 2017-04-01) | How much does a random split overstate performance on future bookings? |
| `duplicates` | `drop` vs `keep` (`cleaning.drop_duplicates`) | How much do duplicates shared by train and test inflate the test score? Also reports ROC-AUC on test rows not seen in train. |
| `budget` | `budget_sweep` (60/300/900 s, all families) + `estimator_family` (lrl1, rf, xgboost, lgbm one at a time) | What does more search time buy, and which family wins on its own? |
| `threshold` | `config` (0.5), `cost_tuned`, `f1_tuned` | Which threshold minimises cost per booking (`metric.cost_false_negative` / `cost_false_positive`)? Chosen on a validation split of **train**; test only reports it. |

```bash
python -m src.experiments --exp split                    # uses training.automl.time_budget_s
python -m src.experiments --exp duplicates --time-budget 120
python -m src.experiments --exp budget --budgets 60 300 900 --families lrl1 rf xgboost lgbm
python -m src.experiments --exp threshold
python -m src.experiments --exp all --time-budget 60     # everything, quickly
```
From Airflow: trigger the `hotel_experiments` DAG (section 4); its runs go to the Docker MLflow
server. Run locally, they go to `mlflow.db` unless you set
`MLFLOW_TRACKING_URI=http://localhost:5001` with the Docker stack up.
Results go to `reports/metrics/experiments/<exp>.json`, and `reports/experiments_summary.md`
is rebuilt with one comparison table per experiment. The `budget` experiment at the default
settings takes about 30 minutes (60 + 300 + 900 s, plus 4 × 300 s for the families); use
`--time-budget` to shorten the per-family searches.

## Data versioning (DVC)

DVC tracks the data and Git tracks small pointer files, so any version can be restored into the same paths (`data/raw/` and `data/processed/`). Nothing is copied or renamed when switching versions.

| Git tag | What it is | Clean rows | Train / test | Cancel rate | Logistic regression ROC-AUC |
|---|---|---|---|---|---|
| `data-raw` | The Kaggle file, untouched (119,390 rows, 32 columns) | n/a | n/a | 37.0% | n/a |
| `data-v1` | Default: duplicates dropped, random 80/20 split | 85,786 | 68,628 / 17,158 | 27.6% | 0.8105 |
| `data-v2` | Duplicates kept (`config/config_keep_duplicates.yaml`), random 80/20 split | 119,208 | 95,366 / 23,842 | 37.1% | 0.8734 |

v2 scores higher only because identical bookings land in both train and test, which is why v1 is the default. Saved EDA summaries and baseline metrics for each version are in `reports/versioning/`. To rebuild v2: `python -m src.pipeline --config config/config_keep_duplicates.yaml --step clean --step split`.

Switch versions:
```bash
git checkout data-v1                  # or data-v2, data-raw
dvc checkout data/processed.dvc       # restore the processed data for that tag
git checkout main && dvc checkout     # return to the latest version
```
On the tags, use `dvc checkout data/processed.dvc` and not a plain `dvc checkout`: the tags predate a `.gitignore` fix, and a plain checkout there deletes the raw CSV. On `main` a plain `dvc checkout` is safe.

The `.gitignore` ignores only `data/raw/*.csv`. The earlier `data/raw/*` rule made DVC skip the raw file on checkout and push. No DVC remote is configured yet, so each teammate downloads the CSV from Kaggle and checks it with `md5 data/raw/hotel_bookings.csv` (expected `5bf588c5a949443e021fb7c847d31b27`).

Every training run in MLflow records which data it used. `src/train.py` logs `train_md5` and `test_md5` (the files), `git_commit`, `dvc_processed_md5` (the hash in `data/processed.dvc`) and `data_version` (the `data-v*` tag whose pointer has that same hash). `data_version` is blank when git or the pointer file is unavailable, for example in a container without `.git`. If you re-run the split without `dvc add`, `data_version` still follows the pointer, so compare it with `train_md5`.

---

## Team contributions

| Member | Contribution |
|---|---|
| **Yining Mao** | Project setup: GitHub repo, CI (GitHub Actions, Ruff, pytest) and the shared config; data loading and validation, cleaning (leakage columns including the parking-space leak found in the EDA, duplicates, missing values) and the train/test split; EDA (10 slide charts in a shared UChicago chart style) and an accuracy review of the cleaning and EDA; metric definition (ROC-AUC, F1, precision, recall, cost per booking) and baselines (dummy, logistic regression); training pipeline: FLAML AutoML over 5 algorithm families with 5-fold cross-validation, the final sklearn pipeline, test evaluation with charts, a quality gate and the MLflow Model Registry (`@champion`); the `hotel_cancellation_pipeline` Airflow DAG (9 tasks) and the Docker setup (Airflow + MLflow server); merging the team's work |
| **Akshaya Ganesh** | Monitoring and drift detection: Evidently data, prediction and target drift plus classification quality, for a clean replay of later bookings and the four corrupted-batch scenarios from the proposal (out-of-range values, swapped columns, unseen categories, dropped fields), with a two-layer check (API schema, then Evidently) and a clean-vs-corrupted comparison that isolates each corruption; prediction drift and performance monitoring with the MLflow champion; a replay client that sends bookings to the live API; the prediction-log production check; the `hotel_monitoring` Airflow DAG with an optional retraining trigger; MLflow logging and tests |
| **Emily Xue** | Data versioning: DVC tracking for the raw and processed data, tagged versions `data-raw`, `data-v1` (duplicates dropped) and `data-v2` (duplicates kept), a roll back and forward test between them with a baseline comparison, the data version logged on every MLflow training run, and a fix for a `.gitignore` rule that made DVC delete the raw file on checkout and skip it on push |
| **Dora Li** | Deployment: FastAPI service with a Pydantic-validated `/predict` (plus batch, health, model info, model reload and a prediction log for monitoring), Docker image + compose service; shared feature engineering for training and serving; MLflow experiments (random vs time split, duplicates, AutoML budget, cost-tuned threshold) + the `hotel_experiments` Airflow DAG |

## Contributing

1. `git checkout main && git pull`
2. `git checkout -b feat/<short-name>` (e.g. `feat/mlflow-automl`, `feat/fastapi`, `feat/evidently`)
3. Commit, `git push -u origin feat/<short-name>`, open a Pull Request.
4. CI must be green and one teammate must review before merging.
