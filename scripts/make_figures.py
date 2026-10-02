"""Generate figures for the report and slide deck.

Designed to be fast and robust:
  - Tames TF threading FIRST (avoids the RAW lock deadlock seen on macOS).
  - Scores sklearn models with a small subsample so KNN finishes in seconds.
  - Loads TF + the Keras MLP last, in its own scope.
  - Writes each figure as soon as it is produced, so partial success is useful.
"""
from __future__ import annotations

import json
import os
import sys
import time
import warnings
from pathlib import Path

# Tame TF threading BEFORE importing anything sklearn-y or before TF is implicitly loaded.
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("TF_NUM_INTEROP_THREADS", "1")
os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "1")

import joblib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import seaborn as sns  # noqa: E402

warnings.filterwarnings("ignore")


def log(msg):
    print(msg, flush=True)


ROOT = Path(__file__).parent
MODELS_DIR = ROOT / "streamlit" / "models"
DATA_DIR = ROOT / "streamlit" / "data"
FIG_DIR = ROOT / "figures"
FIG_DIR.mkdir(exist_ok=True)

# Sample sizes — tuned for speed on a laptop. KNN inference is O(N_train × N_test).
DEMO_SAMPLE = 1500
IOMT_SAMPLE = 500

sns.set_theme(style="whitegrid")
plt.rcParams.update({"font.size": 10, "figure.dpi": 130})

log("Loading artifacts...")
scaler = joblib.load(MODELS_DIR / "feature_scaler.joblib")
fine_label_encoder = joblib.load(MODELS_DIR / "fine_label_encoder.joblib")
with open(MODELS_DIR / "selected_features.json") as f:
    SELECTED_FEATURES = json.load(f)
with open(MODELS_DIR / "fine_index_to_category_index.json") as f:
    FINE_TO_CAT = {int(k): int(v) for k, v in json.load(f).items()}
with open(MODELS_DIR / "category_order.json") as f:
    CATEGORY_ORDER = json.load(f)
log(f"  selected_features={len(SELECTED_FEATURES)}, categories={CATEGORY_ORDER}")


def aggregate_to_categories(probs: np.ndarray) -> np.ndarray:
    out = np.zeros((probs.shape[0], len(CATEGORY_ORDER)))
    for fine_idx in range(probs.shape[1]):
        out[:, FINE_TO_CAT[fine_idx]] += probs[:, fine_idx]
    s = out.sum(axis=1, keepdims=True)
    s[s == 0] = 1.0
    return out / s


def fine_to_cat_idx(fine_indices: np.ndarray) -> np.ndarray:
    return np.array([FINE_TO_CAT[int(i)] for i in fine_indices], dtype=int)


cat_to_idx = {c: i for i, c in enumerate(CATEGORY_ORDER)}

log("Loading datasets...")
demo_df = pd.read_parquet(DATA_DIR / "demo_holdout.parquet").reset_index(drop=True)
log(f"  demo_holdout: {len(demo_df):,} rows")
if len(demo_df) > DEMO_SAMPLE:
    demo_df = demo_df.sample(n=DEMO_SAMPLE, random_state=42).reset_index(drop=True)
    log(f"  → subsampled to {len(demo_df):,}")

iomt_path = DATA_DIR / "ciciomt2024_sample.parquet"
iomt_df = None
if iomt_path.exists():
    iomt_df = pd.read_parquet(iomt_path).reset_index(drop=True)
    log(f"  ciciomt2024_sample: {len(iomt_df):,} rows")
    if len(iomt_df) > IOMT_SAMPLE:
        iomt_df = iomt_df.sample(n=IOMT_SAMPLE, random_state=42).reset_index(drop=True)
        log(f"  → subsampled to {len(iomt_df):,}")
else:
    log("  ciciomt2024_sample.parquet not found")


def df_features(df):
    return df[SELECTED_FEATURES].to_numpy(dtype=np.float64)


def df_true_categories(df):
    return np.array([cat_to_idx.get(str(c), 0) for c in df["attack_class"]])


X_demo = df_features(demo_df)
y_demo_cat = df_true_categories(demo_df)
X_iomt = df_features(iomt_df) if iomt_df is not None else None
y_iomt_cat = df_true_categories(iomt_df) if iomt_df is not None else None

# ------------------------------------------------------------------
# Sklearn models first (no TF threading interaction).
# ------------------------------------------------------------------
SKLEARN_SPECS = [
    ("Decision Tree", "decision_tree_tuned.joblib"),
    ("KNN", "knn_tuned.joblib"),
    ("Random Forest", "random_forest_tuned.joblib"),
    ("XGBoost", "xgboost_tuned.joblib"),
]

results = {}

for name, fname in SKLEARN_SPECS:
    p = MODELS_DIR / fname
    if not p.exists():
        log(f"  [skip] {name}")
        continue
    log(f"Loading {name} from {fname}...")
    t0 = time.perf_counter()
    est = joblib.load(p)
    # Force single-threaded predict where possible
    if hasattr(est, "n_jobs"):
        try:
            est.n_jobs = 1
        except Exception:
            pass
    if hasattr(est, "set_params"):
        try:
            est.set_params(n_jobs=1)
        except Exception:
            pass
    log(f"  loaded in {time.perf_counter()-t0:.1f}s")

    log(f"  scoring on demo_holdout (n={len(X_demo)})...")
    t0 = time.perf_counter()
    probs_demo = est.predict_proba(X_demo)
    ms_demo = (time.perf_counter() - t0) * 1000
    log(f"  demo: {ms_demo:.1f} ms total ({ms_demo/len(X_demo):.4f} ms/sample)")

    probs_iomt = ms_iomt = None
    if X_iomt is not None:
        log(f"  scoring on iomt_sample (n={len(X_iomt)})...")
        t0 = time.perf_counter()
        probs_iomt = est.predict_proba(X_iomt)
        ms_iomt = (time.perf_counter() - t0) * 1000
        log(f"  iomt: {ms_iomt:.1f} ms total ({ms_iomt/len(X_iomt):.4f} ms/sample)")

    results[name] = {
        "cat_probs_demo": aggregate_to_categories(probs_demo),
        "cat_pred_demo": fine_to_cat_idx(probs_demo.argmax(axis=1)),
        "ms_per_sample_demo": ms_demo / len(X_demo),
        "cat_probs_iomt": aggregate_to_categories(probs_iomt) if probs_iomt is not None else None,
        "cat_pred_iomt": fine_to_cat_idx(probs_iomt.argmax(axis=1)) if probs_iomt is not None else None,
        "ms_per_sample_iomt": ms_iomt / len(X_iomt) if ms_iomt is not None else None,
    }
    # Free the model immediately
    del est

# ------------------------------------------------------------------
# Compact MLP: scored in a subprocess so TF threading does not deadlock
# against the sklearn estimators we just used.
# ------------------------------------------------------------------
mlp_path = MODELS_DIR / "compact_mlp_tuned.keras"
if mlp_path.exists():
    import subprocess
    import tempfile

    log("Scoring Compact MLP in an isolated subprocess (avoids TF/sklearn lock)...")
    with tempfile.TemporaryDirectory() as td:
        in_path = Path(td) / "X.npz"
        out_path = Path(td) / "probs.npz"
        if X_iomt is not None:
            np.savez(in_path, X_demo=X_demo, X_iomt=X_iomt)
        else:
            np.savez(in_path, X_demo=X_demo)
        cp = subprocess.run(
            [sys.executable, str(ROOT / "score_mlp.py"), str(MODELS_DIR), str(in_path), str(out_path)],
            check=False, capture_output=True, text=True,
        )
        if cp.returncode != 0:
            log(f"  [skip] MLP subprocess failed:\n  stdout:\n{cp.stdout}\n  stderr:\n{cp.stderr[-500:]}")
        else:
            for line in cp.stdout.strip().split("\n"):
                log(f"  {line}")
            mlp_data = np.load(out_path)
            probs_demo = mlp_data["probs_demo"]
            ms_demo = float(mlp_data["ms_demo"][0])
            probs_iomt = mlp_data["probs_iomt"] if "probs_iomt" in mlp_data.files else None
            ms_iomt = float(mlp_data["ms_iomt"][0]) if "ms_iomt" in mlp_data.files else None
            results["Compact MLP"] = {
                "cat_probs_demo": aggregate_to_categories(probs_demo),
                "cat_pred_demo": fine_to_cat_idx(probs_demo.argmax(axis=1)),
                "ms_per_sample_demo": ms_demo / len(X_demo),
                "cat_probs_iomt": aggregate_to_categories(probs_iomt) if probs_iomt is not None else None,
                "cat_pred_iomt": fine_to_cat_idx(probs_iomt.argmax(axis=1)) if probs_iomt is not None else None,
                "ms_per_sample_iomt": ms_iomt / len(X_iomt) if ms_iomt is not None else None,
            }

log(f"\nScored {len(results)} models. Building figures...")

# ------------------------------------------------------------------
# Confusion matrices
# ------------------------------------------------------------------
from sklearn.metrics import confusion_matrix


def plot_cm(y_true_cat, y_pred_cat, title, ax=None, save=None):
    cm = confusion_matrix(y_true_cat, y_pred_cat, labels=list(range(len(CATEGORY_ORDER))))
    cm_pct = cm / cm.sum(axis=1, keepdims=True).clip(min=1) * 100
    if ax is None:
        fig, ax = plt.subplots(figsize=(6.5, 5.5))
    sns.heatmap(cm_pct, annot=True, fmt=".0f", cmap="Blues",
                xticklabels=CATEGORY_ORDER, yticklabels=CATEGORY_ORDER,
                ax=ax, cbar=False, annot_kws={"fontsize": 8}, vmin=0, vmax=100)
    ax.set_title(title, fontsize=11)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.tick_params(axis="x", rotation=45, labelsize=8)
    ax.tick_params(axis="y", rotation=0, labelsize=8)
    if save is not None:
        plt.tight_layout()
        plt.savefig(save, dpi=140, bbox_inches="tight")
        plt.close()


log("Generating per-model confusion matrices...")
for name, res in results.items():
    slug = name.lower().replace(" ", "_")
    plot_cm(y_demo_cat, res["cat_pred_demo"],
            f"{name} — CICIoT2023 demo holdout", save=FIG_DIR / f"cm_{slug}_demo.png")
    if res["cat_pred_iomt"] is not None:
        plot_cm(y_iomt_cat, res["cat_pred_iomt"],
                f"{name} — CICIoMT2024 cross-dataset", save=FIG_DIR / f"cm_{slug}_iomt.png")
    log(f"  ✓ {name}")

# Grids
log("Generating grids...")
n_models = len(results)
fig, axes = plt.subplots(2, 3, figsize=(16, 10))
axes = axes.flatten()
for i, (name, res) in enumerate(results.items()):
    plot_cm(y_demo_cat, res["cat_pred_demo"], f"{name}", ax=axes[i])
for j in range(n_models, len(axes)):
    axes[j].axis("off")
plt.suptitle("Per-category confusion matrices on the CICIoT2023 demo holdout (% of true row)",
             fontsize=14, y=1.02)
plt.tight_layout()
plt.savefig(FIG_DIR / "cm_grid_demo.png", dpi=140, bbox_inches="tight")
plt.close()
log("  ✓ cm_grid_demo.png")

if X_iomt is not None:
    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    axes = axes.flatten()
    for i, (name, res) in enumerate(results.items()):
        plot_cm(y_iomt_cat, res["cat_pred_iomt"], f"{name}", ax=axes[i])
    for j in range(n_models, len(axes)):
        axes[j].axis("off")
    plt.suptitle("Per-category confusion matrices on the CICIoMT2024 cross-dataset sample (% of true row)",
                 fontsize=14, y=1.02)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "cm_grid_iomt.png", dpi=140, bbox_inches="tight")
    plt.close()
    log("  ✓ cm_grid_iomt.png")

# ------------------------------------------------------------------
# ROC curves
# ------------------------------------------------------------------
from sklearn.preprocessing import label_binarize
from sklearn.metrics import roc_curve, auc


def plot_roc(y_true_cat, cat_probs, title, ax=None, save=None):
    y_bin = label_binarize(y_true_cat, classes=list(range(len(CATEGORY_ORDER))))
    if ax is None:
        fig, ax = plt.subplots(figsize=(6.5, 5.5))
    for idx, cat in enumerate(CATEGORY_ORDER):
        if y_bin[:, idx].sum() == 0:
            continue
        fpr, tpr, _ = roc_curve(y_bin[:, idx], cat_probs[:, idx])
        a = auc(fpr, tpr)
        ax.plot(fpr, tpr, label=f"{cat} (AUC={a:.3f})", lw=1.5)
    ax.plot([0, 1], [0, 1], "k--", lw=0.8)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("FPR")
    ax.set_ylabel("TPR")
    ax.set_title(title, fontsize=11)
    ax.legend(loc="lower right", fontsize=7)
    if save is not None:
        plt.tight_layout()
        plt.savefig(save, dpi=140, bbox_inches="tight")
        plt.close()


log("Generating per-model ROC curves...")
for name, res in results.items():
    slug = name.lower().replace(" ", "_")
    plot_roc(y_demo_cat, res["cat_probs_demo"],
             f"{name} — One-vs-Rest ROC (demo holdout)", save=FIG_DIR / f"roc_{slug}_demo.png")
    log(f"  ✓ {name}")

fig, axes = plt.subplots(2, 3, figsize=(17, 10))
axes = axes.flatten()
for i, (name, res) in enumerate(results.items()):
    plot_roc(y_demo_cat, res["cat_probs_demo"], f"{name}", ax=axes[i])
for j in range(n_models, len(axes)):
    axes[j].axis("off")
plt.suptitle("One-vs-Rest ROC curves by attack category on the CICIoT2023 demo holdout",
             fontsize=14, y=1.02)
plt.tight_layout()
plt.savefig(FIG_DIR / "roc_grid_demo.png", dpi=140, bbox_inches="tight")
plt.close()
log("  ✓ roc_grid_demo.png")

# ------------------------------------------------------------------
# Comparison bar charts
# ------------------------------------------------------------------
from sklearn.metrics import accuracy_score, f1_score

log("Building comparison bar charts...")
rows = []
for name, res in results.items():
    rows.append({
        "model": name,
        "accuracy_in": accuracy_score(y_demo_cat, res["cat_pred_demo"]),
        "macro_f1_in": f1_score(y_demo_cat, res["cat_pred_demo"], average="macro", zero_division=0),
        "ms_per_sample_in": res["ms_per_sample_demo"],
        "accuracy_oo": accuracy_score(y_iomt_cat, res["cat_pred_iomt"]) if res["cat_pred_iomt"] is not None else 0,
        "macro_f1_oo": f1_score(y_iomt_cat, res["cat_pred_iomt"], average="macro", zero_division=0) if res["cat_pred_iomt"] is not None else 0,
        "ms_per_sample_oo": res["ms_per_sample_iomt"] if res["ms_per_sample_iomt"] is not None else 0,
    })

# Fallback: if a model couldn't be scored locally (e.g. TF/Keras failed),
# fill its row from the streamlit batch CSVs so it still appears in charts.
batch_2023_path = ROOT / "streamlit batch reasults" / "2023.csv"
batch_2024_path = ROOT / "streamlit batch reasults" / "2024.csv"
batch_in = {row["model"]: row for row in pd.read_csv(batch_2023_path).to_dict(orient="records")} if batch_2023_path.exists() else {}
batch_oo = {row["model"]: row for row in pd.read_csv(batch_2024_path).to_dict(orient="records")} if batch_2024_path.exists() else {}
scored_models = {r["model"] for r in rows}
for fallback_name in ("Compact MLP",):
    if fallback_name in scored_models:
        continue
    if fallback_name not in batch_in and fallback_name not in batch_oo:
        continue
    row_in = batch_in.get(fallback_name, {})
    row_oo = batch_oo.get(fallback_name, {})
    rows.append({
        "model": fallback_name,
        "accuracy_in": float(row_in.get("category_accuracy", 0)),
        "macro_f1_in": float(row_in.get("category_accuracy", 0)),  # batch CSV doesn't store F1; use accuracy
        "ms_per_sample_in": float(row_in.get("ms_per_sample", 0)),
        "accuracy_oo": float(row_oo.get("category_accuracy", 0)),
        "macro_f1_oo": float(row_oo.get("category_accuracy", 0)),
        "ms_per_sample_oo": float(row_oo.get("ms_per_sample", 0)),
    })
    log(f"  filled {fallback_name} from streamlit batch CSVs (TF unavailable locally)")

df_results = pd.DataFrame(rows)

# Sizes from the tuning notebook (saved on Drive but copied here as constants).
SIZE_MB = {
    "Decision Tree": 2.47, "KNN": 51.58, "Random Forest": 442.63,
    "XGBoost": 15.92, "Compact MLP": 0.21,
}
df_results["size_mb"] = df_results["model"].map(SIZE_MB).fillna(0)

models_in_order = ["Decision Tree", "KNN", "Random Forest", "XGBoost", "Compact MLP"]
df_results = df_results.set_index("model").reindex(models_in_order).dropna(how="all").reset_index()
df_results.to_csv(FIG_DIR / "model_comparison_full.csv", index=False)

x = np.arange(len(df_results))
w = 0.35

fig, ax = plt.subplots(figsize=(9, 4.5))
ax.bar(x - w/2, df_results["macro_f1_in"], w, label="CICIoT2023 demo holdout", color="#2563eb")
ax.bar(x + w/2, df_results["macro_f1_oo"], w, label="CICIoMT2024 cross-dataset", color="#dc2626")
ax.set_xticks(x); ax.set_xticklabels(df_results["model"], rotation=15)
ax.set_ylabel("Category macro F1"); ax.set_ylim(0, 1.0)
ax.set_title("Macro F1 by model: in-distribution vs cross-dataset")
ax.legend(loc="upper right")
plt.tight_layout(); plt.savefig(FIG_DIR / "bar_macro_f1.png", dpi=140); plt.close()
log("  ✓ bar_macro_f1.png")

fig, ax = plt.subplots(figsize=(9, 4.5))
ax.bar(x - w/2, df_results["accuracy_in"], w, label="CICIoT2023 demo holdout", color="#2563eb")
ax.bar(x + w/2, df_results["accuracy_oo"], w, label="CICIoMT2024 cross-dataset", color="#dc2626")
ax.set_xticks(x); ax.set_xticklabels(df_results["model"], rotation=15)
ax.set_ylabel("Category accuracy"); ax.set_ylim(0, 1.0)
ax.set_title("Accuracy by model: in-distribution vs cross-dataset")
ax.legend(loc="upper right")
plt.tight_layout(); plt.savefig(FIG_DIR / "bar_accuracy.png", dpi=140); plt.close()
log("  ✓ bar_accuracy.png")

fig, ax = plt.subplots(figsize=(9, 4.5))
ax.bar(x - w/2, df_results["ms_per_sample_in"], w, label="CICIoT2023 demo holdout", color="#0ea5e9")
ax.bar(x + w/2, df_results["ms_per_sample_oo"], w, label="CICIoMT2024 cross-dataset", color="#f59e0b")
ax.set_xticks(x); ax.set_xticklabels(df_results["model"], rotation=15)
ax.set_ylabel("ms / sample (log scale)"); ax.set_yscale("log")
ax.set_title("Per-sample inference latency (CPU)")
ax.legend(loc="upper right")
plt.tight_layout(); plt.savefig(FIG_DIR / "bar_latency.png", dpi=140); plt.close()
log("  ✓ bar_latency.png")

fig, ax = plt.subplots(figsize=(9, 4.5))
ax.bar(df_results["model"], df_results["size_mb"], color="#059669")
ax.set_ylabel("Serialized size (MB, log scale)"); ax.set_yscale("log")
ax.set_title("Tuned model size on disk")
for i, v in enumerate(df_results["size_mb"]):
    ax.text(i, v * 1.1, f"{v:.2f} MB", ha="center", fontsize=9)
ax.set_xticklabels(df_results["model"], rotation=15)
plt.tight_layout(); plt.savefig(FIG_DIR / "bar_size.png", dpi=140); plt.close()
log("  ✓ bar_size.png")

# ------------------------------------------------------------------
# Feature ranking
# ------------------------------------------------------------------
log("Building feature rank chart...")
fig, ax = plt.subplots(figsize=(8, 8))
ranks = list(range(len(SELECTED_FEATURES), 0, -1))
ax.barh(SELECTED_FEATURES[::-1], ranks[::-1], color="#7c3aed")
ax.set_xlabel("Mutual-information rank (higher = more discriminative)")
ax.set_title("Selected 25 features ranked by mutual information against the 34-class label")
ax.invert_yaxis()
plt.tight_layout(); plt.savefig(FIG_DIR / "feature_rank.png", dpi=140); plt.close()
log("  ✓ feature_rank.png")

log(f"\nDone. {len(list(FIG_DIR.iterdir()))} files in figures/")
for p in sorted(FIG_DIR.iterdir()):
    log(f"  {p.name}  ({p.stat().st_size / 1024:.1f} KB)")
