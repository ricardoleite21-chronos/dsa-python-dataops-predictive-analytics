"""Comparação de classificadores; seleção e limiar exclusivamente na validação."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    fbeta_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .dataset import FEATURES, TARGET, temporal_split


def encode():
    return ColumnTransformer(
        [
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                ["family"],
            ),
            ("numeric", StandardScaler(), [x for x in FEATURES if x != "family"]),
        ]
    )


def evaluate(y, p, threshold):
    pred = (p >= threshold).astype(int)
    return {
        "average_precision": float(average_precision_score(y, p)),
        "roc_auc": float(roc_auc_score(y, p)),
        "brier": float(brier_score_loss(y, p)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "f2": float(fbeta_score(y, pred, beta=2, zero_division=0)),
        "confusion_matrix": confusion_matrix(y, pred, labels=[0, 1]).tolist(),
        "alerts": int(pred.sum()),
        "threshold": float(threshold),
    }


def threshold_f2(y, p):
    grid = np.arange(0.10, 0.91, 0.025)
    return float(
        max(grid, key=lambda t: (fbeta_score(y, p >= t, beta=2, zero_division=0), t))
    )


def keras_predictions(xtrain, ytrain, xval, xtest, seed):
    """TensorFlow opcional. Não usa dados de teste no treinamento."""
    import os

    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    os.environ.setdefault("TF_NUM_INTEROP_THREADS", "1")
    os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "1")
    import tensorflow as tf

    tf.keras.utils.set_random_seed(seed)
    model = tf.keras.Sequential(
        [
            tf.keras.Input(shape=(xtrain.shape[1],)),
            tf.keras.layers.Dense(24, activation="relu"),
            tf.keras.layers.Dense(12, activation="relu"),
            tf.keras.layers.Dense(1, activation="sigmoid"),
        ]
    )
    model.compile(optimizer=tf.keras.optimizers.Adam(0.003), loss="binary_crossentropy")
    # Treino por batches explícitos: evita threads extras de tf.data em sandbox.
    rng = np.random.default_rng(seed)
    for _ in range(12):
        perm = rng.permutation(len(xtrain))
        for i in range(0, len(perm), 128):
            ix = perm[i : i + 128]
            model.train_on_batch(
                xtrain[ix].astype("float32"), ytrain[ix].astype("float32")
            )
    return (
        np.asarray(model(xval.astype("float32"), training=False)).reshape(-1),
        np.asarray(model(xtest.astype("float32"), training=False)).reshape(-1),
        tf.__version__,
    )


def run_classification(df, output, seed=2023, deep=True):
    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)
    train, val, test = temporal_split(df)
    ys = [part[TARGET].to_numpy() for part in (train, val, test)]
    models = {
        "Prevalence baseline": DummyClassifier(strategy="prior"),
        "Logistic regression": LogisticRegression(max_iter=500, random_state=seed),
        "Random forest": RandomForestClassifier(
            n_estimators=140,
            min_samples_leaf=8,
            max_depth=10,
            n_jobs=2,
            random_state=seed,
        ),
    }
    predictions = {}
    for name, model in models.items():
        pipeline = Pipeline([("preprocess", encode()), ("classifier", model)])
        pipeline.fit(train[FEATURES], ys[0])
        predictions[name] = (
            pipeline.predict_proba(val[FEATURES])[:, 1],
            pipeline.predict_proba(test[FEATURES])[:, 1],
        )
    tf_version = None
    if deep:
        prep = encode()
        xtrain = prep.fit_transform(train[FEATURES])
        valp, testp, tf_version = keras_predictions(
            xtrain,
            ys[0],
            prep.transform(val[FEATURES]),
            prep.transform(test[FEATURES]),
            seed,
        )
        predictions["TensorFlow MLP"] = (valp, testp)
    scores = {}
    for name, (pval, ptest) in predictions.items():
        threshold = threshold_f2(ys[1], pval)
        scores[name] = {
            "validation": evaluate(ys[1], pval, threshold),
            "test": evaluate(ys[2], ptest, threshold),
        }
    candidates = [k for k in scores if k != "Prevalence baseline"]
    selected = max(
        candidates, key=lambda k: scores[k]["validation"]["average_precision"]
    )
    details = test[
        ["run_id", "started_at", "family", "duration_min", "sla_min", "failed", TARGET]
    ].copy()
    threshold = scores[selected]["validation"]["threshold"]
    details["risk_probability"] = predictions[selected][1]
    details["alert"] = (details.risk_probability >= threshold).astype(int)
    # Policy for triage: quantile fixed on validation, not a guaranteed quota on test.
    priority_threshold = float(np.quantile(predictions[selected][0], 0.70))
    details["priority"] = (details.risk_probability >= priority_threshold).astype(int)
    priority = {
        "policy": "validation 70th percentile (roughly top 30% validation)",
        "validation": evaluate(ys[1], predictions[selected][0], priority_threshold),
        "test": evaluate(ys[2], predictions[selected][1], priority_threshold),
    }
    details.to_csv(out / "test_predictions.csv", index=False)
    pr = []
    for name, (_, p) in predictions.items():
        precision, recall, _ = precision_recall_curve(ys[2], p)
        pr.extend(
            {"model": name, "precision": float(a), "recall": float(b)}
            for a, b in zip(precision, recall)
        )
    pd.DataFrame(pr).to_csv(out / "precision_recall.csv", index=False)
    splits = {
        label: {
            "rows": len(p),
            "start": p.started_at.min(),
            "end": p.started_at.max(),
            "prevalence": float(p[TARGET].mean()),
        }
        for label, p in zip(("train", "validation", "test"), (train, val, test))
    }
    return {
        "selected": selected,
        "selection": "validation average precision",
        "threshold_selection": "validation F2, fixed grid 0.10–0.90",
        "features": FEATURES,
        "target": TARGET,
        "splits": splits,
        "models": scores,
        "priority_policy": priority,
        "tensorflow_version": tf_version,
    }
