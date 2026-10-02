# IoT Intrusion Detection on CICIoT2023

Multi-class intrusion detection for IoT network traffic. We benchmark seven classifiers on CICIoT2023 and test how well they transfer to CICIoMT2024, a second dataset captured with the same flow-feature pipeline.

**CS 258: Computer Communication Systems** (Prof. Navrati Saxena) · San José State University · Spring 2026

**Team:** Jakob Kauffmann ([@JakobKauffmann](https://github.com/JakobKauffmann)) and Zhuoqun Wei

<a href="docs/report.pdf"><img src="docs/report-preview.png" width="340" alt="First page of the project report"></a>&nbsp;&nbsp;<a href="docs/slides.pdf"><img src="docs/slides-preview.png" width="340" alt="Title slide of the project presentation"></a>

**[Read the report (PDF)](docs/report.pdf)** · **[Slides (PDF)](docs/slides.pdf)** · **[Live demo app (Streamlit)](https://github.com/JakobKauffmann/streamlit)**

## Results

From the report:

- **In distribution** (CICIoT2023 test split), Random Forest and XGBoost reach at least 99.4% fine-grained accuracy and at least 0.85 category macro-F1.
- **Cross-dataset** (CICIoMT2024 sample), the ranking inverts: the compact MLP (56.0%) and KNN (55.5%) lead in category accuracy, while the tree models fall to 26 to 44%.
- The report reads this as a generalization and memorization trade-off with direct consequences for deploying CICIoT2023-trained classifiers on IoT gateways.

Plots and the full model comparison table are in [`figures/`](figures/).

## Approach

- **Labels:** 33 fine-grained attack subtypes, aggregated into 7 attack categories plus benign traffic.
- **Models:** Decision Tree, KNN, Random Forest, XGBoost, a compact MLP, a 1D-CNN, and TabNet.
- **Tuning:** Optuna or manual search over a 4-way stratified split that reserves a never-touched 5% demo holdout.
- **Transfer test:** the tuned models are scored on a CICIoMT2024 sample.
- **Demo:** five of the tuned models run in a Streamlit live-replay simulator ([demo repo](https://github.com/JakobKauffmann/streamlit)).

## Repository layout

```
notebooks/01_research_pipeline.ipynb      Data loading, preprocessing, baselines, tree ensembles, compact MLP, evaluation plots
notebooks/02_hyperparameter_tuning.ipynb  Optuna tuning and the 4-way split
notebooks/03_cnn_tabnet.ipynb             Research pipeline extended with the 1D-CNN and TabNet models
notebooks/04_live_demo.ipynb              Colab version of the live demo and the CICIoMT2024 transfer test
scripts/                                  Figure generation and MLP scoring helpers
figures/                                  Plots and the model comparison table
docs/                                     Report, slides, and the Colab running guide
```

## Running

The notebooks ran in Google Colab with data on Google Drive. Follow [`docs/RUNNING_GUIDE.md`](docs/RUNNING_GUIDE.md), and point the `PROJECT_ROOT` paths in each notebook's configuration cell at your own copy of the data.

Datasets are not included. CICIoT2023 is available from the [Canadian Institute for Cybersecurity](https://www.unb.ca/cic/datasets/iotdataset-2023.html), which also publishes CICIoMT2024.
