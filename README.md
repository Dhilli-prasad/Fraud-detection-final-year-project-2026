# InsureAI — Leakage-Aware and Calibrated Machine Learning for Explainable Auto Insurance Claim Fraud Risk Assessment

An academic research project for an investigator-facing auto insurance claim
fraud risk assessment application. The planned system brings together tabular
claim analysis, vehicle damage image analysis, registration number OCR,
explainability, and a bilingual retrieval-augmented assistant.

## Current milestone

Steps 1–9 are documented complete. Steps 10 and 11 have software foundations,
but authorized training data/model weights are unavailable. Step 12 has its
software foundation and the local embedding runtime, but RAG remains disabled
until a knowledge source with documented reuse permission is available and a
manually labeled retrieval evaluation passes. Step 13 provides the Streamlit
application and local claim workflow. Step 14 final evaluation is pending.

The frozen model is XGBoost with sigmoid calibration and threshold
`0.0413937886823599`. Risk tiers are disabled. On the saved development
evaluation subset, precision was about 7.04%, recall 90.11%, and the review
workload 74.73%. This is not final-test performance or production evidence.

## Project structure

```text
.
├── app.py
├── requirements.txt
├── .env.example
├── configs/
│   ├── imbalance_experiments.yaml
│   ├── calibration.yaml
│   ├── threshold_selection.yaml
│   ├── risk_classification.yaml
│   ├── baseline_models.yaml
│   └── preprocessing.yaml
├── README.md
└── src/
    ├── data_exploration/
    │   ├── annotation_validator.py
    │   ├── image_profile.py
    │   ├── leakage_audit.py
    │   └── tabular_profile.py
    ├── preprocessing/
    │   ├── data_cleaning.py
    │   ├── data_split.py
    │   ├── feature_audit.py
    │   ├── preprocessing_pipeline.py
    │   └── schema_validator.py
    ├── models/
    │   ├── baseline_models.py
    │   ├── compare_experiments.py
    │   ├── imbalance_strategies.py
    │   ├── model_evaluation.py
    │   ├── model_registry.py
    │   ├── model_visualizations.py
    │   ├── train_imbalance_experiments.py
    │   ├── train_calibrators.py
    │   └── train_baselines.py
    ├── calibration/
    │   ├── calibration.py
    │   ├── calibration_metrics.py
    │   └── calibration_plots.py
    ├── decision/
    │   ├── decision_metrics.py
    │   ├── prediction_service.py
    │   ├── risk_tiers.py
    │   └── threshold_selection.py
    └── insurance_fraud/
        ├── __init__.py
        ├── dashboard/
        ├── damage/
        ├── explainability/
        ├── fraud/
        ├── rag/
        └── registration/
├── datasets/
│   ├── raw/
│   ├── processed/
│   ├── annotations/
│   └── metadata/
├── reports/
│   ├── eda/
│   ├── dataset_audit/
│   ├── preprocessing/
│   ├── baseline_models/
│       └── plots/
│   └── imbalance_experiments/
│       └── plots/
├── tests/
├── DATASET_GUIDE.md
├── DATASET_AUDIT.md
├── DATA_LEAKAGE_REPORT.md
├── FEATURE_AVAILABILITY_MATRIX.csv
├── PREPROCESSING_REPORT.md
├── SPLIT_REPORT.md
├── STEP_03_SUMMARY.md
├── STEP_04_SUMMARY.md
├── STEP_05_SUMMARY.md
├── STEP_06_SUMMARY.md
├── STEP_07_SUMMARY.md
└── STEP_08_SUMMARY.md
```

The research modules are implemented under `src/`; the Step 13 interface lives
in `src/dashboard/` and is wired to the existing services. The former package
directories are not the active UI implementation:

- `fraud/` — tabular insurance claim fraud assessment
- `damage/` — vehicle damage image analysis
- `registration/` — vehicle registration number OCR
- `explainability/` — SHAP-based explanations
- `rag/` — Gemini-powered English and Telugu RAG assistant
- `src/dashboard/` — investigator-facing Streamlit interface and lazy services

The product feature packages under `insurance_fraud/` remain reserved for
later application capabilities. The preprocessing package contains reusable
data preparation, while `src/models/` contains the current experimental
baseline and imbalance-strategy training and validation code.

`src/data_exploration/` contains reusable profiling and review-only audit
utilities. Dataset archives, model artifacts, and selected detailed reports
are excluded from Git.
Dataset recommendations, licenses, download conditions, and caveats are
documented in `DATASET_GUIDE.md`.

## Requirements

- Python 3.12
- pip

## Setup and run

From the project root in PowerShell:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip install -r requirements-dev.txt
python -m pip install -r requirements-chatbot.txt
streamlit run app.py
```

If PowerShell prevents virtual environment activation, allow it for the
current terminal only, then activate the environment:

```powershell
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope Process
.\.venv\Scripts\Activate.ps1
```

Alternatively, run Streamlit without activating the environment:

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

The app opens the InsureAI multipage dashboard. A Gemini API key is optional;
live API calls remain disabled. The app requires no authorized damage/OCR
dataset and reports those models unavailable until their checkpoints exist.

The optional chatbot/RAG install adds CPU PyTorch, Sentence Transformers, and
CPU FAISS. The verified `intfloat/multilingual-e5-small` model uses the MIT
license and is cached under ignored `artifacts/rag/model_cache/`. To prepare or
verify it explicitly from the approved Hugging Face publisher:

```powershell
.\.venv\Scripts\python.exe -c "from sentence_transformers import SentenceTransformer; m=SentenceTransformer('intfloat/multilingual-e5-small', cache_folder='artifacts/rag/model_cache', device='cpu'); print(m.max_seq_length)"
```

The app does not automatically download models or knowledge documents. RAG
answers remain disabled without a permission-reviewed corpus, a built FAISS
index, and a passing manually labeled retrieval evaluation. Gemini calls stay
off until the project owner separately approves paid API requests and enables
`GEMINI_API_ENABLED=true` locally.

## Streamlit Community Cloud deployment

Streamlit Cloud installs the root `requirements.txt` and runs `app.py`.
Select Python **3.12** in the Cloud app's **Advanced settings**; Community
Cloud does not use `runtime.txt` to select Python. The root requirements now
contain only the dashboard runtime packages. Research and test-only packages
are in `requirements-dev.txt`; optional RAG/Gemini and OCR packages remain in
their separate profiles. Local Windows paths are resolved from source files
with `pathlib`, so application paths do not depend on a drive letter or
current working directory.

The minimum authorized files for tabular research assessment are
`artifacts/selected_model/provisional_calibrated_model.joblib` and its
matching `provisional_calibrated_model.json`. They are currently excluded by
`.gitignore`, so a clean Cloud checkout reports the model unavailable until
the owner authorizes a deployment channel for these frozen files. Keep the
joblib and metadata from the same frozen release; do not retrain or regenerate
either. The metadata alone supports the schema/status display, not prediction.
Before staging an authorized private deployment copy, verify both files from
the project root with `python scripts/verify_cloud_artifacts.py`. The check
compares file hashes with `FINAL_EVALUATION_FREEZE.json`; it does not load the
pickle or access any dataset. Keep the tracked freeze record in the deployment
checkout; the app uses it to reject missing or modified artifacts before load.
The recommended channel, if redistribution is authorized, is a separate
private GitHub deployment repository connected to Community Cloud through its
managed read-only deploy-key access. No credentials belong in the app. The
current repository does not establish written rights to redistribute the
model, so no private artifact bundle has been staged.

The validated local SHAP service additionally requires
`artifacts/explainability/explanation_manifest.json` and the authorized
development-only training background at
`datasets/processed/insurance_claims/splits/development/train.csv`. This CSV
is not a suitable public deployment artifact. Do not add it to a public
repository. SHAP is therefore reported unavailable on Cloud unless an
approved, privacy-reviewed deployment alternative is supplied; it is not
required for tabular prediction. Damage detection, plate localization, and
RAG each remain unavailable when their authorized assets are absent.

To configure Gemini in Streamlit Cloud, use **App settings → Secrets** and
add only values approved for live use:

```toml
GEMINI_API_ENABLED = "false"
GEMINI_PAID_CALLS_APPROVED = "false"
GEMINI_MODEL = "gemini-3.5-flash-lite"
INSUREAI_PUBLIC_DEMO_MODE = "true"
```

Secrets are read at runtime and are never displayed. Both call gates default
to false and must independently be true before a request can be sent. Do not
put secrets in source control, screenshots, logs, or claim context. Account
and region support still require a separately authorized successful request.
No API call is needed for deployment verification.

Cloud storage is ephemeral and the prototype has no authentication or
encryption. Do not submit real claimant information or private images to a
public Cloud deployment. Missing artifacts and optional services show an
unavailable status and do not produce substitute predictions.

For a public Community Cloud app, set
`INSUREAI_PUBLIC_DEMO_MODE = "true"` in Streamlit Secrets. This disables all
claim record, registration, image, interactive explanation, and assistant
workflows. The risk page offers two fixed synthetic input combinations and
runs the existing frozen model without database access. It has no free-text
claim fields, uploads, or persistence. Numeric placeholders are 0/1 because
the approved metadata declares no ranges; the inputs are not representative
claims. If authorized model artifacts are absent, the demo returns no output.
A deployment without this flag has the local research workflow enabled; do
not share it publicly. The setting is a deployment safety gate, not
authentication.

Run the complete suite with the known workspace-safe temporary directory:

```powershell
.\.venv\Scripts\python.exe -m pytest -q -p no:cacheprovider --basetemp .pytest-tmp
```

## Step 13 dashboard

The app includes overview, claim submission, tabular research assessment,
vehicle damage analysis, registration verification, calibrated SHAP
explanations, assistant, claim history, research performance, and settings /
system status pages. Claims are stored locally in ignored SQLite and images
under ignored `private_claim_images/`. This prototype is not encrypted and has
no authentication. Do not use it for real claimant information on a shared
computer.

The actual 23-feature schema comes from the frozen model metadata. Categorical
choices are read from the fitted model encoder; metadata has no numerical
ranges, so none are invented. The saved model's local SHAP explainer is built
lazily from the Step 9 manifest's recorded 1994 training rows. The 1996 final
test partition is never read by the dashboard.

## Step 3: dataset exploration

Install the project's declared dependencies in the existing Python 3.12
environment (this command is not run automatically):

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Profile the locally extracted carclaims CSV. The target is explicitly
supplied; the tool does not assume a target column name. Reports and plots are
written under `reports/eda/` by default:

```powershell
.\.venv\Scripts\python.exe .\src\data_exploration\tabular_profile.py `
  .\datasets\processed\insurance_claims\carclaims.csv `
  --target FraudFound
```

Inspect an image dataset and its available annotations:

```powershell
.\.venv\Scripts\python.exe .\src\data_exploration\image_profile.py `
  .\datasets\raw\vehicle_damage
```

Run the preliminary leakage audit (heuristics only; no features are removed):

```powershell
.\.venv\Scripts\python.exe .\src\data_exploration\leakage_audit.py `
  .\datasets\processed\insurance_claims\carclaims.csv `
  --target FraudFound
```

Run focused tests:

```powershell
.\.venv\Scripts\python.exe -m pytest
```

No datasets are included or downloaded by these commands. Read
`DATASET_GUIDE.md` and obtain approval before downloading large or access-
restricted datasets. Keep registration numbers, claim information, API keys,
and generated detailed reports private.

## Configuration and data

`.env.example` documents local Gemini and claim-retention setting names. Copy
it to `.env` only if configuring locally. Keep `GEMINI_API_ENABLED=false`;
setting a key does not authorize a request. Paid calls require separate
approval. `.env` and local data/output directories are excluded by `.gitignore`.
Do not commit credentials, private claim data, or generated datasets.

The Step 4 configuration is `configs/preprocessing.yaml`. It identifies the
target, reversible missing-value codes, conservative feature set, model-family
preprocessing choices, and chronological years. Generated reports and split
data remain local and are excluded from Git.

## Step 4: leakage-aware preprocessing

Review the [feature availability matrix](./FEATURE_AVAILABILITY_MATRIX.csv),
[preprocessing report](./PREPROCESSING_REPORT.md), and
[split report](./SPLIT_REPORT.md) before using any features. Availability
decisions are provisional because this benchmark has no authoritative
insurer-provided claim-time data dictionary.

Regenerate a separate cleaned copy, validate the configured feature list, and
create chronological partitions:

```powershell
.\.venv\Scripts\python.exe -m src.preprocessing.data_cleaning `
  --config .\configs\preprocessing.yaml
.\.venv\Scripts\python.exe -m src.preprocessing.feature_audit `
  --config .\configs\preprocessing.yaml
.\.venv\Scripts\python.exe -m src.preprocessing.data_split `
  --config .\configs\preprocessing.yaml
.\.venv\Scripts\python.exe -m pytest
```

The split is 1994 training, 1995 validation, and 1996 final test. Only the
training and validation files are placed in the development folder; the
final-test CSV is isolated under `splits/holdout/`. Do not inspect it for
feature selection, tuning, calibration, or threshold choices. Learned
imputation, one-hot encoding, and scaling are fitted only by fitting the
preprocessing pipeline on training features. The pipeline can then transform
validation data; during later cross-validation, pass the complete pipeline
inside each fold.

Logistic Regression uses median imputation and standard scaling for numeric
features. Random Forest, XGBoost, and LightGBM use the same imputers and
one-hot encoding but do not scale numeric values. No resampling, feature
selection, calibration, SHAP, or model fitting was performed during Step 4.

## Step 5: baseline models

The configured baseline experiment fits Logistic Regression, Random Forest,
XGBoost, LightGBM, and a majority-prior DummyClassifier on the 1994 training
split, then evaluates on the 1995 validation split. All models use the Step 4
23-feature allowlist and a fixed 0.5 threshold. Average Precision is the
primary comparison metric. The baseline script has no final-test path and
rejects holdout/final-test paths as inputs.

Run from the project root in PowerShell:

```powershell
.\.venv\Scripts\python.exe -m src.models.train_baselines `
  --config .\configs\baseline_models.yaml
.\.venv\Scripts\python.exe -m pytest -q
```

Outputs are written to `reports/baseline_models/` and
`artifacts/baseline_models/`. The report includes actual validation metrics,
confusion matrices, plots, and per-model Joblib pipelines with JSON metadata.
Use `--overwrite` only after reviewing existing outputs. These experiments do
not include class weights, resampling, threshold optimization, probability
calibration, SHAP, or production selection. Keep the 1996 holdout sealed for
later evaluation.

## Step 6: imbalance experiments

Compare the existing four unweighted baseline artifacts with class-weighted,
SMOTENC, and random-undersampling variants. The predeclared sampling ratio is
0.5. SMOTENC imputes data, scales numeric fields for neighbor distance,
ordinal-encodes categories, resamples, then one-hot encodes; all resampling is
inside an `imblearn.pipeline.Pipeline`, so it runs only during fit. The
validation set remains unchanged. The training configuration contains no
final-test path.

Install the declared Step 6 dependency (if not already installed), run the
experiment, and test:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m src.models.train_imbalance_experiments `
  --config .\configs\imbalance_experiments.yaml
.\.venv\Scripts\python.exe -m pytest -q
```

Outputs are written to `reports/imbalance_experiments/` and
`artifacts/imbalance_experiments/`; Step 5 baseline artifacts are not
overwritten. When rerunning after reviewing prior outputs, explicitly pass
`--overwrite`. Weighting/resampling can change probability quality, so none
of these scores are calibrated. The validation results are exploratory and
should not be repeatedly tuned against the same split.

## Steps 7 and 8: calibration and threshold analysis

The calibration runner verifies the saved Step 5 and Step 6 model outputs,
then partitions the existing 1995 validation data reproducibly into calibration
fit (40%), selection (30%), and development evaluation (30%) subsets. No
reliable row-level timestamp is available, so the internal split is stratified
with seed 42. The 1995 set had previously informed model selection; these
subsets are therefore not fully independent. The runner loads only the 1995
validation file, freezes the fitted base pipelines, fits sigmoid/isotonic
calibrators only on the calibration subset, and chooses the model and threshold
using only the selection subset. It evaluates the frozen choice once on the
development-evaluation subset.

Run the combined experiment from the project root in PowerShell:

```powershell
.\.venv\Scripts\python.exe -m src.models.train_calibrators `
  --config .\configs\calibration.yaml `
  --threshold-config .\configs\threshold_selection.yaml `
  --risk-config .\configs\risk_classification.yaml
.\.venv\Scripts\python.exe -m pytest -q
```

The runner refuses to replace non-empty output folders unless you explicitly
add `--overwrite` after reviewing the previous artifacts. Calibration pipelines
are written to `artifacts/calibrated_models/`; the provisional selected
research artifact is stored separately in `artifacts/selected_model/`. Reports
and plots are under `reports/calibration/` and `reports/threshold_selection/`.
Step 7/8 reports are also available at the project root. Risk tiers are emitted
only if their data-derived boundaries are ordered and validated; otherwise the
service returns continuous probability plus a binary review recommendation.
Predictions are research indicators and must never automatically approve or
reject a claim.
