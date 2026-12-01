# Scholarship Finder — Deep Learning

A starter project for matching student profiles with scholarship opportunities.
This first version provides a clean Python project structure and a baseline
content-based ranking pipeline. It is not yet a trained deep-learning model:
real scholarship/student data and a defined prediction target are needed first.

## Quick start (Windows / macOS / Linux)

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS/Linux:
source .venv/bin/activate

python -m pip install --upgrade pip
pip install -r requirements.txt
python -m src.main
```

## Project layout

- `data/`: sample and future datasets
- `notebooks/`: exploration and experiments
- `src/data/`: loading data
- `src/preprocessing/`: feature preparation
- `src/models/`: model definitions
- `src/training/`: training entry points
- `src/evaluation/`: evaluation metrics
- `src/prediction/`: scholarship ranking
- `tests/`: automated tests
- `configs/`: project configuration

## Important

The included CSV is synthetic demonstration data. Do not use it to make
real scholarship eligibility decisions. Always verify requirements with
the scholarship provider.

## Kaggle preprocessing

Extract [Global Scholarship Opportunities](https://www.kaggle.com/datasets/somyadipghosh/global-scholarship-opportunities-dataset)
into `data/raw/kaggle/scholarship_text/` and
[Text Detection in the Documents](https://www.kaggle.com/datasets/trainingdatapro/text-detection-in-the-documents)
into `data/raw/kaggle/document_images/`. Run `python -m src.preprocessing.kaggle`
from the project root. It writes a cleaned scholarship CSV and resized
document images with bounding-box annotations under `data/processed/kaggle/`.
The document images are for text detection and are separate from the scholarship listings.
