# NeuroProgress AI

**An educational workspace for exploring longitudinal cognitive data and brain imaging.**

Python · Streamlit · Neuroimaging · Computer Vision · SQLite · Machine Learning

[▶ Open the live demo](https://patriciosva-neuroprogress.streamlit.app/)

> **Project status:** Research and portfolio prototype. No Alzheimer’s prediction model, clinical validation or patient data is included. Not for clinical use.

## At a glance

NeuroProgress AI brings together three ways to explore the engineering behind neuroimaging research:

1. **Brain imaging:** browse the MNI152 anatomical reference in axial, coronal and sagittal planes, or inspect image processing.
2. **Longitudinal data:** import authorized, pseudonymous cognitive measurements to visualize observations over time and query cohort summaries using SQL.
3. **Machine learning:** train and evaluate a separate neural network on handwritten digits. This model does not process MRI or predict disease.

The project is a foundation for future work with authorized longitudinal research data. It does not currently establish a relationship between imaging and cognitive change or make a prognosis.

## Application preview

**Imaging workspace — MNI152 reference template**

![Axial, coronal and sagittal views of the MNI152 T1 reference template in the NeuroProgress imaging workspace](docs/images/mni152-anatomical-planes.png)

The views show a population-derived anatomical reference distributed with [Nilearn](https://nilearn.github.io/stable/modules/generated/nilearn.datasets.load_mni152_template.html), not an individual patient's scan.

**Image processing — reference and Gaussian smoothing**

![Side-by-side comparison of an MNI152 reference slice and a Gaussian-smoothed version in the NeuroProgress image processing interface](docs/images/mni152-image-processing.png)

The smoothing is an educational image-processing operation; it does not identify disease or measure progression.

## Public demo and local research mode

The repository provides two entrypoints:

- `public_app.py` starts the **public portfolio demo**. CSV and NIfTI uploads and the persistent SQLite experiment ledger are disabled. The digit experiment runs for the current session only, without saving results. This is the file to select for public hosting.
- `app.py` starts the **local research prototype**, with authorized CSV/NIfTI uploads and a local SQLite digit-experiment ledger. Use it only in a private, access-controlled environment, and do not upload identifiable clinical data. This is not production or clinical software.

Run the public version locally with `python -m streamlit run public_app.py`. For Streamlit Community Cloud, select the repository, the `main` branch and **`public_app.py`** as the main file. Do not deploy `app.py` publicly: its research upload and SQLite features are intended only for controlled local use. No app in this repository predicts Alzheimer’s disease.

## Longitudinal research workspace (local mode)

Import an authorized CSV (maximum 10 MB) with columns `subject_id,visit_month,measure,score`. Each row represents one participant, one elapsed time from baseline in months, and one named cognitive measure. IDs must be pseudonymous, months non-negative, scores numeric and finite, and duplicate subject/month/measure rows are rejected. Measure names and scoring conventions must be consistent. The interface plots actual observations, and queries cohort summaries using temporary in-memory SQLite. No example patient data is bundled.

Optionally, after selecting a participant with two visits, upload two authorized 3-D NIfTI-1 files (.nii or .nii.gz, maximum 40 MB per file) and manually associate them with visits for side-by-side viewing. The user must verify both associations. Images are reoriented to canonical voxel axes but not registered, and independently scaled for display; identical relative slice positions may show different anatomy. This cannot measure atrophy or establish progression.

Uploads are handled in session memory, not written to the experiment database; nevertheless, use only data you are authorized to process, in a private access-controlled environment. The application has no authentication, encryption or clinical security controls, so do not deploy it publicly or upload identifiable clinical data.

## What you can explore

- Navigate axial, sagittal and coronal slices of the skull-stripped MNI152 template.
- Compare a slice with a Gaussian-smoothed version and inspect its intensity histogram. Images are independently normalized for display; intensity is not a biomarker or tissue volume.
- Train a fully connected 64 → 64 → 10 neural network on scikit-learn's handwritten digits, with a held-out image test set, a confusion matrix and training-loss curve.
- Store digit experiment metadata, aggregate metrics and confusion matrices in a local SQLite database.

## Run locally

Requires Python 3.10–3.12. From this folder in a VS Code terminal:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest -q
python -m streamlit run app.py
```

On Windows, use `python` instead of `python3`, and activate using `.\.venv\Scripts\Activate.ps1`. The MNI template is distributed with Nilearn; the app does not download OASIS data. Open the address printed in the terminal. The local database is created in `data/` and excluded from Git.

## Image provenance and limitations

[Nilearn's MNI152 template](https://nilearn.github.io/stable/modules/generated/nilearn.datasets.load_mni152_template.html) is a skull-stripped T1-weighted anatomical template. Slice indices refer to voxels in the template; the application does not provide anatomical orientation markers, registration, segmentation, clinical measurements or interpretation. Display images are scaled using the 99th percentile of positive values and resized with bilinear interpolation; smoothing and rescaling alter visual appearance. The histogram displays positive original slice intensities in arbitrary units.

The [scikit-learn digits dataset](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html) is a separate non-clinical dataset of 1,797 digit images. A stratified 80/20 image split and fixed seed are used. Standardization is fitted within the training pipeline. Early stopping uses a validation subset of training data. The images have no patient identifiers, so this experiment cannot demonstrate participant-level splitting. Repeated tuning against the shown test set compromises its use for final evaluation. Digit metrics have no bearing on MRI or medical performance.

## A responsible path toward neuroscience

Before working with OASIS-2, review the [official access page and current data-use terms](https://sites.wustl.edu/oasisbrains/request-access/), obtain any required authorization and keep data on secure access-controlled systems. Do not publish restricted files. Define the cohort, outcome and prediction time before modeling. Split by participant before preprocessing, keep all scans and visits together, prevent future information and label leakage, and fit transformations inside training folds. Use participant-level validation and an untouched test set, report uncertainty and subgroup performance, and obtain appropriate domain and ethics review before clinical research claims.

## Files

- `public_app.py` — public demo entrypoint with uploads and persistent storage disabled
- `app.py` — local research interface and shared application logic
- `mri.py` — MNI152 and research NIfTI loading, slice extraction and display processing
- `longitudinal.py` — visit validation and in-memory SQL summaries
- `core.py` — digit model and SQLite experiment storage
- `tests/` — MRI processing and experiment persistence checks

## Publishing a copy

Review the project and run its tests. To publish your own copy, create an empty GitHub repository, then run from this directory:

```bash
git init
git add .
git commit -m "Build educational neuroimaging workspace"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/neuroprogress-ai.git
git push -u origin main
```

Replace `YOUR_USERNAME`. Do not commit private or restricted data, credentials, or local databases. The project code is available under the MIT License; see [LICENSE](LICENSE). Third-party datasets, templates and dependencies are subject to their own terms.
