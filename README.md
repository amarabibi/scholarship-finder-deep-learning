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

## Train and view results offline

After preprocessing, run `python -m src.training.train` from the project root.
Open `data/processed/kaggle/dashboard.html` in a browser. The exported HTML
contains the listing search, text classifier, evaluation scores, and
annotated examples from the image test set. It runs without a server or
an internet connection.

The text baseline uses multinomial naive Bayes to classify listings by
category and holds out groups of identical normalized titles. The image
baseline uses three-nearest-neighbor classification on annotated crops
and holds out entire documents. It predicts region types from supplied
boxes. Model artifacts and evaluation counts are saved as JSON in `models/`.
These baselines measure category and region classification.

## Find scholarships from a CV

Run the Kaggle preprocessing step, then start the local interface with
`python -m src.interface.app`. Open **http://127.0.0.1:8000** and upload a
text-based PDF, DOCX, or UTF-8 TXT file. PDF extraction requires Poppler's
`pdftotext` on your PATH. The matcher ranks the existing listings using
weighted overlap with CV terms, favors recent deadlines, and displays
the matched terms and source links. Provider and government links are
identified by domain. Aggregator links are labeled as listing sources.
The dataset is a snapshot, and a match does not establish eligibility.

For optional OpenAI summaries, set `OPENAI_API_KEY` in your local environment
before starting the app. You can override the default API model with
`OPENAI_MODEL`. Enable the summary checkbox after uploading a CV. The API
receives matching terms and the top listings' metadata, while the full CV
stays local. Local matching also works offline.
