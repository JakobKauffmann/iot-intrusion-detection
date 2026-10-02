# CICIoT2023 Colab Running Guide

This guide matches [notebooks/01_research_pipeline.ipynb](../notebooks/01_research_pipeline.ipynb).

## 1. Open the notebook in Google Colab

Upload the notebook to Colab or open it from Google Drive.

Recommended runtime:

- Python 3
- GPU optional

## 2. Download the dataset

Recommended source:

- Official CICIoT2023 page: `https://www.unb.ca/cic/datasets/iotdataset-2023.html`
- Official dataset directory: `https://cicresearch.ca/IOTDataset/CIC_IOT_Dataset2023/`

Fallback public mirror:

- Hugging Face dataset mirror: `https://huggingface.co/datasets/lacg030175/CIC-IoT-2023-full`

## 3. Put the official CSV files into Google Drive

Create this folder in Drive:

`MyDrive/CS258_CICIoT2023/CSV/`

Then extract the downloaded CICIoT2023 CSV files into that `CSV` folder.

The notebook expects this default path:

`/content/drive/MyDrive/CS258_CICIoT2023/CSV/`

## 4. Choose the dataset mode in the notebook

In the configuration cell, set:

- `DATA_SOURCE = "drive"` if you downloaded the official CSV files to Google Drive.
- `DATA_SOURCE = "huggingface"` if you want to use the Hugging Face fallback.

## 5. Run the notebook top to bottom

The notebook performs:

- package installation
- Drive mount
- dataset loading
- preprocessing
- EDA
- feature selection
- Decision Tree and KNN baselines
- Random Forest and XGBoost
- compact MLP
- confusion matrices, ROC curves, inference timing, and model size comparison

## 6. Where outputs are saved

The notebook writes figures and CSV summaries under:

`/content/drive/MyDrive/CS258_CICIoT2023/outputs/`

Important outputs include:

- model comparison table
- category confusion matrices
- ROC curves
- feature importance CSVs
- per-model classification reports

## 7. Recommended first run

Use the default sample sizes first. They are intentionally Colab-friendly.

After the first successful run, increase these values in the config cell if you want a stronger final experiment:

- `MAX_FILES`
- `MAX_ROWS_PER_FILE`
- `MAX_TOTAL_ROWS`
- `TUNING_MAX_ROWS`
- `TOP_K_FEATURES`

## 8. Notes for the final report

The notebook evaluates the fine-grained attack labels and also aggregates them into the 8 higher-level categories:

- Benign
- BruteForce
- DDoS
- DoS
- Mirai
- Recon
- Spoofing
- Web

That means you can use the same notebook outputs for both:

- the 33-attack subtype discussion from the research plan
- the per-category confusion matrices and ROC curves requested in the plan
