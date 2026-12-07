# Hotel Booking Cancellation: End-to-End MLOps

Predict, at the moment a booking is made, how likely it is to be **canceled**. Then run that
model the way a production team would: an automated training pipeline with AutoML, a model
registry with semantic versions, a containerized prediction API, and monitoring that catches
bad or drifting data.

Final project for ADSP 32021 Machine Learning Operations and Inference Engineering,
University of Chicago.

**Team:** Yining Mao, Akshaya Ganesh, Emily Xue, Dora Li

**Stack:** Python, scikit-learn, FLAML, MLflow, Apache Airflow, FastAPI, Docker, Evidently, DVC,
GitHub Actions

---

## Contents

1. [The problem](#the-problem)
2. [Results at a glance](#results-at-a-glance)
3. [Course requirements and where to find them](#course-requirements-and-where-to-find-them)
4. [Architecture](#architecture)
5. [Project structure](#project-structure)
6. [Run it yourself](#run-it-yourself)
7. [How each part works](#how-each-part-works):
   [Data and cleaning](#data-and-cleaning) |
   [Test set isolation](#test-set-isolation) |
   [Metric and baselines](#metric-and-baselines) |
   [Training and the Model Registry](#training-automl-mlflow-and-the-model-registry) |
   [Deployment](#deployment-fastapi-in-docker) |
   [Monitoring](#monitoring-and-drift-detection) |
   [Experiments](#experiments-mlflow) |
   [Data versioning](#data-versioning-dvc) |
   [Tests and CI](#tests-and-ci)
8. [Challenges and future work](#challenges-and-future-work)
9. [Team contributions](#team-contributions)
10. [Contributing](#contributing)

---

## The problem

A bit more than one in four bookings in the cleaned data ends in a cancellation (37% in the
raw file, which is full of duplicate rows). Hotels protect themselves by overbooking, but
without knowing *which* bookings are risky they either leave rooms empty or turn away guests
who do show up.

Our model gives every new booking a cancellation probability, using only what is known when
the booking is made: lead time, deposit type, market segment, price per night, special
requests and so on. A hotel can use it to overbook by the right amount, ask for a deposit on
high-risk bookings, or follow up with those guests before arrival.

- **Data:** [Hotel Booking Demand](https://www.kaggle.com/competitions/hotel-booking-demand/data)
  (Antonio, Almeida and Nunes, 2019): 119,390 bookings at a city hotel and a resort hotel in
  Portugal, arrivals July 2015 to August 2017, 32 columns.
- **Target:** `is_canceled` (1 = canceled, 0 = the guest came).
- **Model output:** `cancel_probability` (0 to 1) and `will_cancel` (probability of 0.5 or more).

---

## Results at a glance

| | Result |
|---|---|
| Model chosen by AutoML | **XGBoost**, the best of 5 algorithm families (70 configurations, 5-fold CV ROC-AUC 0.879) |
| Validation ROC-AUC | **0.875**, against 0.804 for the logistic regression baseline and 0.5 for guessing |
| Registered model | `hotel_cancel_model` **v1.0.0** with the alias `@champion`, served by the API |
| Step 7: clean test set through the API | ROC-AUC **0.881** (expected 0.875), 0 of 29 features drifted, no alert |
| Step 9: random lead time and price | ROC-AUC falls to **0.739**, Evidently flags exactly those two columns, **alert** |
| Step 9: four columns swapped | The API rejects 8,400 of 17,158 bookings, ROC-AUC **0.688** on the rest, 11 of 29 features drift, **alert** |

<p align="center">
  <img src="docs/images/monitoring_before_after.png" width="860"
       alt="ROC-AUC of the deployed model and drifted features for the clean test set and the two corrupted versions">
</p>

---

## Course requirements and where to find them

| # | Requirement | What we built | Where |
|---|---|---|---|
| 1 | Dataset and target | Hotel Booking Demand, target `is_canceled`; raw-data checks, leakage removal and cleaning | [src/data.py](src/data.py), [Data and cleaning](#data-and-cleaning) |
| 2 | Train/test split, test set isolated | Stratified 80/20 split. Everything before deployment uses only train, split again into a fit part and a validation part. The test set is first read in step 7 | [src/data.py](src/data.py), [Test set isolation](#test-set-isolation) |
| 3 | Evaluation metric | ROC-AUC (primary), with F1, precision, recall and cost per booking | [src/metrics.py](src/metrics.py), [Metric and baselines](#metric-and-baselines) |
| 4 | Automated training pipeline with AutoML | Airflow DAG from the raw CSV to a registered model; FLAML compares 5 algorithm families; MLflow logs parameters, metrics and charts; Model Registry with semantic versions | [dags/hotel_pipeline.py](dags/hotel_pipeline.py), [src/train.py](src/train.py), [src/evaluate.py](src/evaluate.py) |
| 5 | Containerization and deployment | FastAPI service in Docker that loads the `@champion` from the registry and returns real-time predictions | [src/api.py](src/api.py), [docker/api.Dockerfile](docker/api.Dockerfile) |
| 6 | Monitoring | Evidently data, prediction and target drift plus classification quality; Evidently UI dashboard; `hotel_monitoring` DAG | [src/monitoring.py](src/monitoring.py), [dags/hotel_monitoring.py](dags/hotel_monitoring.py) |
| 7 | Baseline validation (video) | The clean test set goes through the deployed API; ROC-AUC is compared with the validation baseline; the dashboard shows a healthy baseline | `python -m src.monitoring validate`, [Steps 7 and 9](#steps-7-and-9-the-test-set-through-the-deployed-api) |
| 8 | Corrupt the test data (2+ features) | Random `lead_time` and `adr`; swapped `lead_time`/`adr` and `market_segment`/`distribution_channel`. Four more kinds of corruption in the simulation | `--corrupt random_values`, `--corrupt swapped` |
| 9 | Drift detection (video) | The corrupted test set goes through the API: the metric drops, the corrupted columns are flagged and an alert is raised | [Steps 7 and 9](#steps-7-and-9-the-test-set-through-the-deployed-api) |

Beyond the nine steps: data versioning with DVC, MLflow experiments (random vs time split,
duplicates, AutoML budget, decision threshold) and CI that lints and tests every push.

---

## Architecture

```mermaid
flowchart LR
    subgraph DATA["Data, versioned with DVC"]
        RAW[("Kaggle CSV<br/>data/raw")] --> CLEAN["validate + clean<br/>leakage, duplicates, missing"]
        CLEAN --> SPLIT{"80/20 split"}
        SPLIT --> TRAIN[("train.csv")]
        SPLIT --> TEST[("test.csv<br/>locked until step 7")]
    end
    subgraph PIPE["Airflow DAG: hotel_cancellation_pipeline"]
        TRAIN --> FIT["fit part<br/>80% of train"]
        TRAIN --> VAL["validation part<br/>20% of train"]
        FIT --> AUTOML["FLAML AutoML<br/>5 algorithm families, 5-fold CV"]
        AUTOML --> FINAL["final sklearn pipeline<br/>preprocessing + model"]
        FIT --> BASE["baselines<br/>dummy, logistic regression"]
        FINAL --> EVAL["evaluate on validation<br/>quality gate vs baseline"]
        BASE --> EVAL
        VAL --> EVAL
    end
    subgraph ML["MLflow server"]
        RUNS["tracking<br/>params, metrics, charts"]
        REG["Model Registry<br/>hotel_cancel_model v1.0.0, @champion"]
    end
    AUTOML -.-> RUNS
    EVAL --> REG
    REG --> API["FastAPI in Docker<br/>/predict, /predict/batch"]
    subgraph MON["Airflow DAG: hotel_monitoring (steps 7 and 9)"]
        SEND["send the clean or corrupted<br/>test set to the API"] --> CHECK["metric vs baseline<br/>Evidently drift + quality"]
    end
    TEST --> SEND
    SEND -->|bookings| API
    API -->|predictions, prediction log| CHECK
    CHECK --> DASH["Evidently dashboard<br/>and HTML reports"]
    CHECK -.-> RUNS
    CHECK -->|drift alert| RETRAIN["trigger retraining<br/>(optional)"]
```

Data flows left to right: DVC versions the raw and processed files, Airflow turns them into a
registered model, the API serves that model, and the monitoring DAG sends test data through
the API and checks what comes back.

| Tool | Job in this project | Where it runs |
|---|---|---|
| Apache Airflow 2.10 | Runs the training, experiment and monitoring DAGs | Docker, http://localhost:8080 |
| MLflow 3 | Experiment tracking and the Model Registry | Docker, http://localhost:5001 |
| FLAML | AutoML search over algorithm families | Inside the `run_automl_flaml` task |
| FastAPI | Prediction API with input validation | Docker, http://localhost:8000/docs |
| Evidently 0.7 | Drift and quality reports, the monitoring dashboard | http://localhost:8001 |
| DVC | Versions of the raw and processed data | `data/*.dvc` pointer files in Git |
| GitHub Actions | Ruff and pytest on every push and pull request | [.github/workflows/ci.yml](.github/workflows/ci.yml) |

---

## Project structure

```
├── config/
│   ├── config.yaml                 # paths, target, leakage columns, split, features, metric, training, monitoring
│   └── config_keep_duplicates.yaml # data version v2 (duplicates kept), for the DVC comparison
├── data/                           # raw + processed data (tracked by DVC, not Git)
├── dags/
│   ├── hotel_pipeline.py           # Airflow: raw data -> registered model (9 tasks)
│   ├── hotel_experiments.py        # Airflow: MLflow experiments (manual trigger)
│   └── hotel_monitoring.py         # Airflow: drift simulation + steps 7 and 9 through the API
├── src/
│   ├── config.py                   # load the config, resolve paths
│   ├── data.py                     # load -> validate -> clean -> split (+ the validation part)
│   ├── features.py                 # feature lists + sklearn preprocessing pipeline
│   ├── eda.py                      # EDA charts + summary for the slides
│   ├── metrics.py                  # project metric (ROC-AUC primary, F1/precision/recall, cost)
│   ├── baseline.py                 # dummy + logistic regression baselines
│   ├── train.py                    # FLAML AutoML search + final model, logged to MLflow
│   ├── evaluate.py                 # validation evaluation, quality gate, Model Registry (semver)
│   ├── experiments.py              # split / duplicates / budget / threshold experiments
│   ├── model_charts.py             # AutoML, model and monitoring charts
│   ├── plot_style.py               # shared chart style (UChicago colors)
│   ├── labels.py                   # plain-English names for columns, values, algorithms
│   ├── pipeline.py                 # pipeline steps (used by the CLI and by Airflow)
│   ├── api.py                      # FastAPI service: /predict, /predict/batch, /health, /model
│   └── monitoring.py               # Evidently checks, corrupted batches, validation through the API
├── tests/                          # pytest on synthetic data (no Kaggle file needed)
├── reports/                        # generated: figures/, metrics/, monitoring/, *_summary.md
├── docs/images/                    # screenshots and charts used in this README
├── docker/
│   ├── airflow.Dockerfile          # Airflow image + a separate Python environment for src/
│   └── api.Dockerfile              # prediction API image
├── docker-compose.yml              # Airflow + MLflow server + API
├── requirements*.txt               # dependencies (see "Run it yourself")
├── GITHUB_SETUP.md                 # one-time repo setup notes
└── .github/workflows/ci.yml        # Ruff + pytest on every push / PR
```

---

## Run it yourself

There are two ways to run the project. Both start with steps 1 and 2.

- **Option A, Docker:** Airflow, MLflow and the API in containers. This is how the results
  above were produced, and it is the closest to production.
- **Option B, plain Python:** the same steps as commands on your laptop. Quicker to set up, and
  handy for development.

**You need:** Python 3.10 or newer (CI uses 3.11), [Docker Desktop](https://www.docker.com/products/docker-desktop/)
for option A, and a Kaggle account. The first full run takes about 30 minutes, most of it
building the Docker image and the 5-minute AutoML search.

### Step 1. Install

```bash
git clone https://github.com/ymao21/hotel-cancellation-mlops.git
cd hotel-cancellation-mlops
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt
```

In VS Code, open the folder, then **Cmd+Shift+P > "Python: Select Interpreter" > `.venv`**.

| Dependency file | What it adds |
|---|---|
| `requirements.txt` | Data, EDA, training: pandas, scikit-learn, FLAML, LightGBM, XGBoost, MLflow |
| `requirements-api.txt` | FastAPI and Uvicorn (used by the API image) |
| `requirements-monitoring.txt` | Evidently |
| `requirements-dev.txt` | All of the above plus DVC, Ruff and pytest |

### Step 2. Get the data

1. Open [Hotel Booking Demand on Kaggle](https://www.kaggle.com/competitions/hotel-booking-demand/data)
   and accept the competition rules.
2. Download the bookings CSV and save it as **`data/raw/hotel_bookings.csv`**. If your file
   has another name, rename it or change `paths.raw_data` in `config/config.yaml`.
   With the Kaggle CLI:
   `kaggle competitions download -c hotel-booking-demand -p data/raw && unzip data/raw/*.zip -d data/raw`
3. Check it is the same file we used:
   `md5 data/raw/hotel_bookings.csv` should print `5bf588c5a949443e021fb7c847d31b27`.

### Option A. Everything in Docker

```bash
docker compose up -d --build        # the first build takes 5 to 10 minutes
docker compose exec airflow cat /opt/airflow/standalone_admin_password.txt
```

1. **Train.** Open Airflow at http://localhost:8080 and log in as `admin` with the password
   printed above. Turn on **`hotel_cancellation_pipeline`** and trigger it. It takes about
   7 minutes and ends with a new model version in the registry.

   <p align="center">
     <img src="docs/images/airflow_training_dag.png" width="900"
          alt="Airflow graph of hotel_cancellation_pipeline, all 9 tasks succeeded">
   </p>

2. **Look at the runs.** MLflow is at http://localhost:5001 (experiment `hotel-cancellation`,
   model `hotel_cancel_model`). It uses port 5001 because macOS uses 5000 for AirPlay.
3. **Serve the new model.** The API starts with the stack. Load the new champion and check
   which version it serves:
   ```bash
   curl -X POST localhost:8000/model/reload
   curl localhost:8000/model           # "semantic_version": "1.0.0"
   ```
4. **Validate and monitor (steps 7 and 9).** Trigger **`hotel_monitoring`** in Airflow (about
   3 minutes). Its `validate_api_clean`, `validate_api_random_values` and
   `validate_api_swapped` tasks send the test set through the API; each task log ends with a
   short verdict.
5. **Open the dashboard:**
   ```bash
   evidently ui --workspace monitoring_workspace --port 8001   # then http://localhost:8001
   ```
6. **Stop everything** with `docker compose down`.

Keep the laptop awake and plugged in while training: if it sleeps, Docker pauses but the
5-minute AutoML budget keeps counting, so the search tries far fewer models. Airflow is pinned
to 2.10.5; the DAGs also work on Airflow 3.

**Team rule:** runs whose numbers go on the slides are triggered from Airflow, so they all land
in the same MLflow server. The `python -m ...` commands are for quick checks while coding.

### Option B. Plain Python (no Docker)

```bash
python -m src.pipeline                      # all 9 pipeline steps, about 8 minutes
mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5001     # browse runs and the registry
uvicorn src.api:app --port 8000             # in a second terminal: the API
python -m src.monitoring validate                          # step 7: clean test set
python -m src.monitoring validate --corrupt random_values  # step 9: random lead_time + adr
python -m src.monitoring validate --corrupt swapped        # step 9: swapped columns
evidently ui --workspace monitoring_workspace --port 8001  # dashboard
```

<details>
<summary>Run one pipeline step at a time</summary>

Each Airflow task runs one of these:

```bash
python -m src.pipeline --step validate   # then: clean, split, eda, baseline,
python -m src.pipeline --step automl     #       automl, train, evaluate, register
```

To run the validation against the Docker stack from your laptop instead, point it at the
MLflow container: `MLFLOW_TRACKING_URI=http://localhost:5001 python -m src.monitoring validate`.
</details>

### What you get

| Output | Where |
|---|---|
| EDA charts and summary | `reports/figures/eda_*.png`, `reports/eda_summary.md` |
| Model comparison, evaluation and charts | `reports/model_summary.md`, `reports/figures/automl_*.png`, `model_*.png` |
| Monitoring results | `reports/monitoring_summary.md`, `reports/monitoring/*.html`, `reports/figures/monitoring_before_after.png` |
| Every metric as JSON | `reports/metrics/` |
| Runs, charts and model versions | MLflow |

All of these are rebuilt by the pipeline, so they are not committed to Git.

---

## How each part works

### Data and cleaning

Every run checks the raw file (required columns, a 0/1 target with no gaps, enough rows),
cleans it and writes
`reports/cleaning_report.json` with the rows removed at each step.

| Step | What | Why |
|---|---|---|
| 1 | Drop `reservation_status`, `reservation_status_date`, `assigned_room_type`, `required_car_parking_spaces` | **Leakage**: only known after the outcome or at check-in (none of the 7,416 bookings that asked for parking were canceled) |
| 2 | `children` missing → 0, `country` missing → "Unknown", `agent`/`company` → `has_agent`/`has_company` flags, `meal` "Undefined" → "SC" | Missing values; agent and company are mostly-missing IDs |
| 3 | Remove bookings with 0 guests, negative `adr`, `adr` over 5,000 | Impossible or extreme rows |
| 4 | Add `arrival_month_num`, `arrival_date`, `arrival_weekday`, `total_nights`, `total_guests` | Useful features |
| 5 | Drop duplicate rows (last, so rows that only become identical in step 2 are caught too) | Copies in both train and test inflate the test score (`cleaning.drop_duplicates: false` keeps them) |
| 6 | Rare categories (e.g. small countries) → "infrequent" **inside the model pipeline** | Learned from training data only |

After cleaning: 85,786 bookings and 29 model features. The EDA (`python -m src.pipeline --step
eda`) makes 10 charts for the slides. The cancellation patterns come from the training set
only; the missing-value and leakage checks describe the raw file. For example:

<p align="center">
  <img src="docs/images/eda_lead_time.png" width="720"
       alt="Cancellation rate rises from 9% for bookings made within a week to 44% for bookings made over a year ahead">
</p>

### Test set isolation

**Split:** stratified 80/20 on `is_canceled` with `random_state=42`: 68,628 training and
17,158 test bookings (a time-based split is available with `split.method: time`).

**The test set stays untouched until step 7.** Everything before deployment uses `train.csv`
only, split once more in memory into a **fit part (80%)** and a **validation part (20%)**
(`split.validation_size`, `src.data.train_validation_split`):

| Uses the fit part (54,902) | Uses the validation part (13,726) | Uses `test.csv` (17,158) |
|---|---|---|
| Baselines, AutoML search (5-fold CV), final model | Baseline scores, model evaluation and charts, quality gate | Only steps 7 and 9: `python -m src.monitoring validate` sends it through the deployed API |

The EDA and the experiments also use only the training bookings. A test proves it:
`tests/test_data.py::test_pipeline_end_to_end` moves `test.csv` away right after the split,
runs every training step, and only then puts it back. Each training run also logs the md5 of
`test.csv` to MLflow, which shows the file did not change between the split and step 7.

### Metric and baselines

**Primary metric: ROC-AUC.** Cancellations are the minority class (28%), so accuracy would
reward a model that never predicts a cancellation. What the hotel needs is to rank risky
bookings above safe ones, which is what ROC-AUC measures, and it does not depend on a decision
threshold. It is also the AutoML objective and the quality gate.

**Secondary metrics** at the 0.5 threshold: **F1, precision and recall** for the cancel class,
plus accuracy, PR-AUC, the confusion matrix and an illustrative **cost per booking**: a missed
cancellation (empty room) costs 100, a false alarm (overbooked guest) costs 150
(`metric.cost_false_negative` / `cost_false_positive`).

Results on the validation part of train (13,726 bookings):

| Model | ROC-AUC | F1 | Precision | Recall | Cost per booking |
|---|---|---|---|---|---|
| Dummy (always guesses the average) | 0.500 | 0.000 | 0.000 | 0.000 | 27.64 |
| Logistic regression (baseline) | 0.804 | 0.518 | 0.659 | 0.427 | 25.01 |
| **AutoML: XGBoost** | **0.875** | **0.647** | **0.697** | **0.604** | **21.82** |

### Training: AutoML, MLflow and the Model Registry

The `hotel_cancellation_pipeline` DAG runs these steps in order (diagram in
[Option A](#option-a-everything-in-docker)):

1. **AutoML search** (`run_automl_flaml`): FLAML compares five algorithm families
   (LightGBM, XGBoost, random forest, extra trees, L1 logistic regression) on the **fit part of
   train only**, with 5-fold cross-validation and ROC-AUC as the objective (5-minute budget,
   `training.automl` in the config). The search is one MLflow run with a child run per family
   (best settings, CV score, number of trials).

   <p align="center">
     <img src="docs/images/automl_leaderboard.png" width="680"
          alt="Best cross-validated ROC-AUC per algorithm family: XGBoost 0.879, LightGBM 0.868, extra trees 0.836, logistic regression 0.810, random forest 0.806">
   </p>

2. **Final model** (`train_best_model`): the winning algorithm, with the settings FLAML found,
   is refit on the fit part together with the preprocessing as **one sklearn pipeline**. It is
   logged to MLflow with its input schema, so it takes raw booking columns and returns
   `[P(not canceled), P(canceled)]`.
3. **Evaluation** (`evaluate_on_validation`): ROC-AUC, F1, precision, recall and cost on the
   validation part, plus a ROC curve, confusion matrix and permutation importance (charts in
   `reports/figures/model_*.png`, also attached to the MLflow run). The guest's country, lead
   time, market segment, price per night and special requests matter most.
4. **Registry** (`register_model_mlflow`): if the model beats the logistic regression baseline
   on validation (the quality gate), it becomes a new version of **`hotel_cancel_model`** with
   the alias **`@champion`** and a **semantic version** in its `semver` tag (also in the version
   description and in the API's `GET /model`):

   | Part | Goes up when | Example |
   |---|---|---|
   | MAJOR | The model's input features change (breaking for API callers) | 1.4.0 → 2.0.0 |
   | MINOR | A new model with the same inputs (retrained, other data or algorithm) | 1.0.0 → 1.1.0 |
   | PATCH | The same algorithm, settings and training data are registered again | 1.1.0 → 1.1.1 |

   The first registered version is **1.0.0** (`src.evaluate.next_semver`).

   <p align="center">
     <img src="docs/images/mlflow_registry.png" width="680"
          alt="MLflow Model Registry: hotel_cancel_model version 3 with semver 1.0.0 and the champion alias">
   </p>

<details>
<summary>Load the registered model in Python</summary>

```python
import mlflow
mlflow.set_tracking_uri("sqlite:///mlflow.db")   # or "http://localhost:5001" with Docker
model = mlflow.pyfunc.load_model("models:/hotel_cancel_model@champion")
p_cancel = model.predict(bookings_df)[:, 1]      # bookings_df: the model's feature columns
```
</details>

### Deployment: FastAPI in Docker

The API loads **`models:/hotel_cancel_model@champion`** from MLflow, so train first. It runs
in Docker as part of the stack (`docker compose up -d --build api` on its own), or locally
with `uvicorn src.api:app --port 8000`. Interactive docs: http://localhost:8000/docs.

| Endpoint | What it does |
|---|---|
| `GET /health` | Liveness, and whether a model is loaded |
| `GET /model` | Model URI, registry version, semantic version (e.g. `1.0.0`), decision threshold |
| `POST /predict` | One booking → `cancel_probability`, `will_cancel`, `model_version` |
| `POST /predict/batch` | `{"bookings": [...]}`, up to 1,000 at a time |
| `POST /model/reload` | Load the newest champion without restarting |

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

- **Input validation (Pydantic):** the request takes the raw booking fields known *at booking
  time*. Wrong types, out-of-range values, unknown categories, impossible dates, zero guests
  and leakage columns such as `reservation_status` are rejected with **422**. If no model is
  registered yet, the API still starts and `/predict` returns **503**.
- **Same features in training and serving:** the API builds the model features with the same
  code as cleaning (`src.data.engineer_features`: arrival weekday, total nights, total guests,
  ...).
- **Prediction log:** with `PREDICTION_LOG` set (Docker: `logs/api/predictions.jsonl`), every
  request and its prediction is saved as one JSON line, ready for Evidently drift reports.

### Monitoring and drift detection

#### Steps 7 and 9: the test set through the deployed API

```bash
python -m src.monitoring validate                          # step 7: the clean test set
python -m src.monitoring validate --corrupt random_values  # step 9: random lead_time + adr
python -m src.monitoring validate --corrupt swapped        # step 9: lead_time<->adr, segment<->channel
python -m src.monitoring show --name validate_clean        # print a saved verdict again
```

Each command sends the whole test set to `/predict/batch` (a batch the schema rejects is resent
one booking at a time) and scores the **API's own predictions** against the true outcomes. It
compares them with the baseline from the evaluate step (the validation metrics, what the model
should reach on new bookings), checks that the API serves exactly the registered champion, and
runs Evidently drift and quality reports against the training data. In Airflow these are the
`validate_api_*` tasks of `hotel_monitoring`.

| Test data | Accepted by the API | ROC-AUC (API) | vs baseline 0.875 | Drifted features | Corrupted columns flagged | Alert |
|---|---|---|---|---|---|---|
| Clean (step 7) | 17,158 of 17,158 | 0.881 | +0.006 | 0 of 29 | n/a | no |
| Random `lead_time` and `adr` (step 9) | 17,158 of 17,158 | 0.739 | -0.135 | 2 of 29 | both | **yes** |
| Swapped columns (step 9) | 8,758 of 17,158 | 0.688 | -0.187 | 11 of 29 | all four | **yes** |

**When an alert is raised:** the dataset drifts (half the features or more), the predictions
or the target drift, ROC-AUC falls 0.05 or more below the baseline, the API rejects any
request, or a corrupted column is flagged as drifted. Random values still pass the schema
(they are in range), so only Evidently catches them. About half of the swapped rows fail the
schema first; the rest reach the model and Evidently flags the swapped columns.

Every run is added to the Evidently dashboard (project *Hotel cancellations: deployed API*):

<p align="center">
  <img src="docs/images/evidently_dashboard.png" width="760"
       alt="Evidently dashboard: ROC-AUC 0.88, 0.74 and 0.69 and lead_time drift score 0.01, 3.38 and 0.43 for the clean, random-values and swapped-columns runs">
</p>

The workspace lives in `monitoring_workspace/`. Start the UI with
`evidently ui --workspace monitoring_workspace --port 8001`. To rebuild the projects and
panels from scratch, run `python -m src.monitoring dashboard --reset`.

#### Drift simulation

```bash
python -m src.monitoring                       # every simulated scenario, about 3 minutes
python -m src.monitoring --scenario time unseen
```

These are the first tasks of `hotel_monitoring`. Each scenario compares a reference dataset
with a current one, as planned in the proposal: a clean replay of later bookings, then
corrupted batches.

| `--scenario` | Reference | Current |
|---|---|---|
| `test` | train | test, unchanged: the control, should show no drift |
| `time` | arrivals before 2017-04-01 | arrivals from 2017-04-01, clean (`monitoring.time_cutoff`) |
| `out_of_range` | arrivals before 2017-04-01 | later arrivals, half with impossible lead times (600 to 1,600 days) and prices (800 to 8,000) |
| `swapped` | arrivals before 2017-04-01 | later arrivals, half with `lead_time`<->`adr` and `market_segment`<->`distribution_channel` swapped |
| `unseen` | arrivals before 2017-04-01 | later arrivals, half with a new category (`Metasearch`, room `Z`, country `XXX`, deposit `Prepaid`) |
| `dropped` | arrivals before 2017-04-01 | later arrivals, half with one field left out (`children`, `meal`, `adr`, ...) |
| `random_values` | arrivals before 2017-04-01 | later arrivals, half with random (valid) `lead_time` and `adr` |
| `log` | arrivals before 2017-04-01 | the API prediction log: real requests (production check) |

**Two layers of defence.** Corrupted bookings first go through the API's Pydantic schema
(`src.api.Booking`), exactly as a live request would; what it rejects would get a 422. What
gets through (a new market segment, a missing field that has a default, swapped values that
are still in range) reaches the model, and only Evidently can catch it. For each corruption the
report also compares the corrupted bookings with the same bookings clean, which separates the
columns the corruption changed from normal drift over time.

Four checks run on every scenario that has the data for them:

| Check | Column(s) | Evidently test | Alerts when |
|---|---|---|---|
| Data drift | the 29 model features | Wasserstein / Jensen-Shannon (K-S / chi-square under 1,000 rows) | half the features drift (`monitoring.drift_share`) |
| Prediction drift | `cancel_probability` from the `@champion` | Wasserstein | the prediction distribution drifts |
| Target drift | `is_canceled` | Z-test for two proportions | p < 0.05 **and** the cancel rate moves 2+ points (`min_target_rate_change`) |
| Classification quality | labels vs predictions | `ClassificationPreset` (+ PR-AUC from `src.metrics`) | ROC-AUC falls 0.05+ below the champion's CV ROC-AUC (`max_roc_auc_drop`) |

Classification quality is only scored on labelled data the champion **never trained on**. With
the default random split that is only the `test` scenario. To measure how the model holds up on
later bookings, train with the time split from the proposal:

```yaml
split:
  method: time
  time_cutoff: "2017-04-01"   # same as monitoring.time_cutoff
```

Then the `time` scenario shows the drop (in our run: CV ROC-AUC 0.892 on pre-April bookings,
0.788 on post-April ones, alert), along with target drift (cancel rate 25.3% → 34.5%).

**Outputs:** `reports/monitoring/drift_<scenario>.html` (Evidently drift report),
`quality_<scenario>.html` (classification report, when scored),
`reports/metrics/monitoring/<scenario>.json`, `reports/monitoring_summary.md` (one table for
the slides) and an MLflow run per scenario (filter `tags.step = 'monitoring'`).

<details>
<summary>Live demo against the API, and automatic retraining</summary>

With the API running and `PREDICTION_LOG` set:

```bash
python -m src.monitoring replay --source time --n 1000            # clean post-April bookings
python -m src.monitoring replay --source time --corrupt unseen    # prints 200 vs 422 counts
python -m src.monitoring --scenario log                           # drift on what the API saw
```

In the `hotel_monitoring` DAG, an alert on the prediction log triggers
`hotel_cancellation_pipeline` (retraining) when the run's `retrain_on_drift` param is true.
</details>

### Experiments (MLflow)

`src/experiments.py` runs comparisons on top of the pipeline. Each variant is one run in the
`hotel-cancellation` MLflow experiment, tagged `step=experiment`, `experiment=<name>` and
`variant=<name>` (MLflow UI filter: `tags.step = 'experiment' and tags.experiment = 'split'`).
Each variant re-cleans the raw data, keeps only the bookings of the training set and splits
them in memory into train and a **holdout**, which plays the role of a test set inside the
experiment. The project's test set is never read, and `data/processed/`, the pipeline's metric
files and the Model Registry are not touched.

| `--exp` | Variants | Question |
|---|---|---|
| `split` | `random` vs `time` (cutoff `split.time_cutoff`, 2017-04-01) | How much does a random split overstate performance on future bookings? |
| `duplicates` | `drop` vs `keep` (`cleaning.drop_duplicates`) | How much do duplicates shared by train and holdout inflate the score? Also reports ROC-AUC on holdout rows not seen in train. |
| `budget` | `budget_sweep` (60/300/900 s, all families) + `estimator_family` (lrl1, rf, xgboost, lgbm one at a time) | What does more search time buy, and which family wins on its own? |
| `threshold` | `config` (0.5), `cost_tuned`, `f1_tuned` | Which threshold minimises cost per booking? Chosen on a validation split of **train**; the holdout only reports it. |

```bash
python -m src.experiments --exp split                    # uses training.automl.time_budget_s
python -m src.experiments --exp duplicates --time-budget 120
python -m src.experiments --exp budget --budgets 60 300 900 --families lrl1 rf xgboost lgbm
python -m src.experiments --exp threshold
python -m src.experiments --exp all --time-budget 60     # everything, quickly
```

From Airflow, trigger the **`hotel_experiments`** DAG
(`validate_raw_data → exp_split → exp_duplicates → exp_threshold → exp_budget`). It never
touches the Model Registry, so it can't change the model being served. The tasks run one at a
time because each FLAML search uses every CPU core; for the same reason, don't run it at the
same time as the training DAG. The defaults (`time_budget` 120 s, budgets 60/300/900 s) take
about 40 minutes; to shorten them use **Trigger DAG w/ config**, e.g.
`{"time_budget": 60, "budgets": "60 300"}`.

Results go to `reports/metrics/experiments/<exp>.json`, and `reports/experiments_summary.md`
gets one comparison table per experiment. Run locally, the runs go to `mlflow.db` unless you
set `MLFLOW_TRACKING_URI=http://localhost:5001` with the Docker stack up.

### Data versioning (DVC)

DVC tracks the data and Git tracks small pointer files, so any version can be restored into the
same paths (`data/raw/` and `data/processed/`). Nothing is copied or renamed when switching.

| Git tag | What it is | Clean rows | Train / test | Cancel rate | Logistic regression ROC-AUC |
|---|---|---|---|---|---|
| `data-raw` | The Kaggle file, untouched (119,390 rows, 32 columns) | n/a | n/a | 37.0% | n/a |
| `data-v1` | Default: duplicates dropped, random 80/20 split | 85,786 | 68,628 / 17,158 | 27.6% | 0.8105 |
| `data-v2` | Duplicates kept (`config/config_keep_duplicates.yaml`), random 80/20 split | 119,208 | 95,366 / 23,842 | 37.1% | 0.8734 |

v2 scores higher only because identical bookings land in both train and test, which is why v1
is the default. The baseline scores above were recorded when the versions were tagged, before
the baselines moved to the validation set. Saved EDA summaries and baseline metrics for each
version are in `reports/versioning/`. To rebuild v2:
`python -m src.pipeline --config config/config_keep_duplicates.yaml --step clean --step split`.

```bash
git checkout data-v1                  # or data-v2, data-raw
dvc checkout data/processed.dvc       # restore the processed data for that tag
git checkout main && dvc checkout     # return to the latest version
```

After a new split on `main`, record the new processed data with
`dvc add data/processed && git add data/processed.dvc && git commit -m "Data vN"`.

<details>
<summary>DVC details: tags, the raw file and remotes</summary>

- On the tags, use `dvc checkout data/processed.dvc` and not a plain `dvc checkout`: the tags
  predate a `.gitignore` fix, and a plain checkout there deletes the raw CSV. On `main` a plain
  `dvc checkout` is safe.
- The `.gitignore` ignores only `data/raw/*.csv`. The earlier `data/raw/*` rule made DVC skip
  the raw file on checkout and push.
- No DVC remote is configured yet, so each teammate downloads the CSV from Kaggle and checks
  its md5 (see [Step 2](#step-2-get-the-data)). With a remote, `dvc pull` would replace that
  step (see `GITHUB_SETUP.md`).
- Every MLflow training run records which data it used: `train_md5` and `test_md5` (the
  files), `git_commit`, `dvc_processed_md5` (the hash in `data/processed.dvc`) and
  `data_version` (the `data-v*` tag whose pointer has that same hash). `data_version` is blank
  when git or the pointer file is unavailable, for example in a container without `.git`. If
  you re-run the split without `dvc add`, `data_version` still follows the pointer, so compare
  it with `train_md5`.
</details>

### Tests and CI

```bash
ruff check .          # lint (ruff check . --fix to auto-fix)
pytest                # unit tests + the whole pipeline end to end on synthetic data
```

The tests need no Kaggle file: they build a small synthetic dataset, run every pipeline step
(with the test set moved away), register a model, call the API and run the monitoring checks.
GitHub Actions runs Ruff and pytest on every push and pull request.

---

## Challenges and future work

**Problems we hit and how we solved them**

| Challenge | What we did |
|---|---|
| Target leakage: `reservation_status` matches the outcome exactly, and none of the 7,416 bookings that asked for parking were canceled | Dropped `reservation_status`, `reservation_status_date`, `assigned_room_type` and `required_car_parking_spaces` before modeling (EDA charts 09 and 10) |
| 31,994 exact duplicate rows: copies landing in both train and test inflate the score | Duplicates are dropped by default (cancel rate 37.0% → 27.6%); DVC keeps both data versions (`data-v1` drops, `data-v2` keeps) to compare |
| Uneven time coverage: City Hotel's 2015 data is incomplete and July/August appear in three years | Month-by-month EDA charts use 2016, the only full calendar year |
| Keeping the test set untouched until production validation | Baselines, evaluation, the quality gate, EDA and experiments use train only (fit + validation parts); a test runs the whole training pipeline with `test.csv` moved away |
| The API takes raw booking fields, but the processed test set has flags (`has_agent`) and "Unknown" countries | `src.monitoring.to_api_payload` turns processed rows back into valid requests that reproduce the model inputs exactly |
| Library and container issues: MLflow 3's default `skops` format can't store XGBoost/LightGBM, XGBoost's Linux wheel pulls ~200 MB of GPU libraries, ML libraries clash with Airflow's packages, Airflow's web UI gave up on a busy machine | Saved models with cloudpickle, used `xgboost-cpu`, ran the project code in its own environment inside the Airflow image (BashOperator), raised the web server start timeout |
| A sleeping laptop paused Docker while the 5-minute AutoML clock kept running, so the search tried far fewer models | Run training plugged in and awake (noted in [Option A](#option-a-everything-in-docker)) |
| Real drift over time: trained on bookings before 2017-04-01, ROC-AUC falls from 0.892 (CV) to 0.788 on later ones, and the cancel rate moves from 25.3% to 34.5% | Monitoring flags it (`time` scenario); a time-based split is available (`split.method: time`) |

**Next steps**

- Retrain automatically on recent, labelled bookings when drift fires (today the
  `hotel_monitoring` DAG can trigger the training DAG, but it retrains on the same data).
- A shared DVC remote (e.g. DagsHub or S3) so teammates get the data with `dvc pull`.
- One shared MLflow server in the cloud instead of one per laptop.
- CI/CD: build and push the Docker images in GitHub Actions and deploy the API to a cloud
  service, promoting registry versions from staging to production with aliases.
- Alerts to Slack or email, and Prometheus/Grafana for API latency and request volume.
- Use the cost-tuned decision threshold from the experiments in the API.

---

## Team contributions

| Member | Contribution |
|---|---|
| **Yining Mao** | Project setup: GitHub repo, CI (GitHub Actions, Ruff, pytest) and the shared config; data loading and validation, cleaning (leakage columns including the parking-space leak found in the EDA, duplicates, missing values) and the train/validation/test split that keeps the test set isolated until step 7; EDA (10 slide charts in a shared UChicago chart style) and an accuracy review of the cleaning and EDA; metric definition (ROC-AUC, F1, precision, recall, cost per booking) and baselines (dummy, logistic regression); training pipeline: FLAML AutoML over 5 algorithm families with 5-fold cross-validation, the final sklearn pipeline, validation evaluation with charts, a quality gate and the MLflow Model Registry with semantic versioning (`@champion`); the `hotel_cancellation_pipeline` Airflow DAG (9 tasks) and the Docker setup (Airflow + MLflow server); the architecture diagram and README; merging the team's work |
| **Akshaya Ganesh** | Monitoring and drift detection: Evidently data, prediction and target drift plus classification quality, for a clean replay of later bookings and the four corrupted-batch scenarios from the proposal (out-of-range values, swapped columns, unseen categories, dropped fields), with a two-layer check (API schema, then Evidently) and a clean-vs-corrupted comparison that isolates each corruption; prediction drift and performance monitoring with the MLflow champion; a replay client that sends bookings to the live API; the prediction-log production check; validation of the clean and corrupted test set through the deployed API (steps 7 and 9) and the Evidently dashboard; the `hotel_monitoring` Airflow DAG with an optional retraining trigger; MLflow logging and tests |
| **Emily Xue** | Data versioning: DVC tracking for the raw and processed data, tagged versions `data-raw`, `data-v1` (duplicates dropped) and `data-v2` (duplicates kept), a roll back and forward test between them with a baseline comparison, the data version logged on every MLflow training run, and a fix for a `.gitignore` rule that made DVC delete the raw file on checkout and skip it on push |
| **Dora Li** | Deployment: FastAPI service with a Pydantic-validated `/predict` (plus batch, health, model info, model reload and a prediction log for monitoring), Docker image + compose service; shared feature engineering for training and serving; MLflow experiments (random vs time split, duplicates, AutoML budget, cost-tuned threshold) + the `hotel_experiments` Airflow DAG |

---

## Contributing

1. `git checkout main && git pull`
2. `git checkout -b feat/<short-name>` (e.g. `feat/mlflow-automl`, `feat/fastapi`, `feat/evidently`)
3. Commit, `git push -u origin feat/<short-name>`, and open a pull request.
4. CI must be green and one teammate must review before merging.
