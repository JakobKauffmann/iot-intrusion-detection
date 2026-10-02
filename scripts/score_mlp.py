"""Score the Compact MLP in an isolated process. Called by make_figures.py.

Avoids the TF threading lock that occurs when TF and a previously-used
sklearn estimator share the same Python process on macOS."""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("TF_NUM_INTEROP_THREADS", "1")
os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "1")

import numpy as np
import joblib

import tensorflow as tf
try:
    tf.config.set_visible_devices([], "GPU")
except Exception:
    pass
tf.config.threading.set_intra_op_parallelism_threads(1)
tf.config.threading.set_inter_op_parallelism_threads(1)
from tensorflow import keras


def main():
    if len(sys.argv) != 4:
        sys.stderr.write("usage: score_mlp.py <models_dir> <input_npz> <output_npz>\n")
        sys.exit(2)
    models_dir = Path(sys.argv[1])
    input_npz = Path(sys.argv[2])
    output_npz = Path(sys.argv[3])

    scaler = joblib.load(models_dir / "feature_scaler.joblib")
    print(f"Loading MLP from {models_dir}", flush=True)
    t0 = time.perf_counter()
    model = keras.models.load_model(models_dir / "compact_mlp_tuned.keras", compile=False)
    print(f"  loaded in {time.perf_counter() - t0:.1f}s", flush=True)

    data = np.load(input_npz)
    print(f"  arrays in input: {data.files}", flush=True)

    out = {}
    X_demo = data["X_demo"]
    print(f"Scoring demo (n={len(X_demo)})...", flush=True)
    t0 = time.perf_counter()
    probs_demo = model.predict(scaler.transform(X_demo), verbose=0, batch_size=512)
    elapsed = time.perf_counter() - t0
    out["probs_demo"] = probs_demo
    out["ms_demo"] = np.array([elapsed * 1000.0])
    print(f"  demo: {elapsed*1000:.1f} ms ({elapsed*1000/len(X_demo):.4f} ms/sample)", flush=True)

    if "X_iomt" in data.files:
        X_iomt = data["X_iomt"]
        print(f"Scoring iomt (n={len(X_iomt)})...", flush=True)
        t0 = time.perf_counter()
        probs_iomt = model.predict(scaler.transform(X_iomt), verbose=0, batch_size=512)
        elapsed = time.perf_counter() - t0
        out["probs_iomt"] = probs_iomt
        out["ms_iomt"] = np.array([elapsed * 1000.0])
        print(f"  iomt: {elapsed*1000:.1f} ms ({elapsed*1000/len(X_iomt):.4f} ms/sample)", flush=True)

    np.savez(output_npz, **out)
    print(f"Wrote {output_npz}", flush=True)


if __name__ == "__main__":
    main()
