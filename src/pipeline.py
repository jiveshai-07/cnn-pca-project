"""Data loading, feature extraction, PCA, classification and comparison utilities."""
import json
import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.datasets import load_digits
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from .cnn import CNN

SEED = 42
COMPONENTS = [2, 3, 5, 10, 16, 32, 64]


def load_data(seed=SEED):
    d = load_digits()
    X = (d.images / 16.0)[:, None, :, :]
    return train_test_split(X, d.target, test_size=0.25, stratify=d.target, random_state=seed)


def make_classifiers():
    return {
        "Logistic Regression": LogisticRegression(max_iter=3000),
        "SVM (RBF)": SVC(kernel="rbf", C=10, gamma="scale"),
    }


def eval_clf(clf, Ftr, ytr, Fte, yte, reps=5):
    t = time.perf_counter(); clf.fit(Ftr, ytr); fit_s = time.perf_counter() - t
    t = time.perf_counter()
    for _ in range(reps):
        pred = clf.predict(Fte)
    pred_s = (time.perf_counter() - t) / reps
    return {"accuracy": accuracy_score(yte, pred), "macro_f1": f1_score(yte, pred, average="macro"),
            "fit_s": fit_s, "predict_s": pred_s}, pred


def run(out="artifacts", epochs=40, seed=SEED):
    os.makedirs(out, exist_ok=True)
    Xtr, Xte, ytr, yte = load_data(seed)
    net = CNN(seed=0)
    hist = net.fit(Xtr, ytr, Xte, yte, epochs=epochs)
    net.save(os.path.join(out, "cnn_model.npz"))
    cnn_acc = float((net.predict(Xte) == yte).mean())

    Ftr, Fte = net.features(Xtr), net.features(Xte)
    scaler = StandardScaler().fit(Ftr)
    Str, Ste = scaler.transform(Ftr), scaler.transform(Fte)

    rows = []

    def add(label, dims, var, pca_s, A, B):
        for name, clf in make_classifiers().items():
            r, pred = eval_clf(clf, A, ytr, B, yte)
            rows.append({"features": label, "dims": dims, "explained_variance": var,
                         "classifier": name, "pca_fit_s": pca_s,
                         "feature_matrix_kb": A.nbytes / 1024, **r})
            if label == "Original CNN" and name == "SVM (RBF)":
                fig, ax = plt.subplots(figsize=(6, 5))
                ConfusionMatrixDisplay.from_predictions(yte, pred, ax=ax, colorbar=False, cmap="Blues")
                ax.set_title("Confusion matrix - SVM on original CNN features")
                fig.tight_layout(); fig.savefig(os.path.join(out, "confusion_matrix.png"), dpi=130); plt.close(fig)

    add("Original CNN", Str.shape[1], 1.0, 0.0, Str, Ste)
    for k in COMPONENTS:
        t = time.perf_counter(); pca = PCA(n_components=k, random_state=seed).fit(Str)
        Ptr, Pte = pca.transform(Str), pca.transform(Ste)
        add(f"PCA-{k}", k, float(pca.explained_variance_ratio_.sum()), time.perf_counter() - t, Ptr, Pte)
    pca95 = PCA(n_components=0.95, random_state=seed).fit(Str)
    t = time.perf_counter(); pca95.fit(Str); s = time.perf_counter() - t
    add("PCA (95% variance)", pca95.n_components_, float(pca95.explained_variance_ratio_.sum()), s,
        pca95.transform(Str), pca95.transform(Ste))

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out, "results.csv"), index=False)
    with open(os.path.join(out, "summary.json"), "w") as f:
        json.dump({"cnn_softmax_test_accuracy": cnn_acc, "history": hist,
                   "n_train": int(len(ytr)), "n_test": int(len(yte)),
                   "components_95": int(pca95.n_components_)}, f, indent=2)
    make_plots(out, df, hist, Xtr, Xte, ytr, yte, Str, ytr)
    print(df.round(4).to_string(index=False))
    print("CNN softmax test accuracy:", round(cnn_acc, 4))
    return df


def make_plots(out, df, hist, Xtr, Xte, ytr, yte, Str, y):
    h = pd.DataFrame(hist)
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ax[0].plot(h.epoch, h.loss); ax[0].set(title="CNN training loss", xlabel="epoch", ylabel="loss")
    ax[1].plot(h.epoch, h.train_acc, label="train"); ax[1].plot(h.epoch, h.test_acc, label="test")
    ax[1].set(title="CNN accuracy", xlabel="epoch"); ax[1].legend()
    fig.tight_layout(); fig.savefig(os.path.join(out, "cnn_training.png"), dpi=130); plt.close(fig)

    pca = PCA().fit(Str)
    cum = np.cumsum(pca.explained_variance_ratio_)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(range(1, len(cum) + 1), cum, marker=".")
    ax.axhline(0.95, ls="--", c="gray")
    ax.set(title="Cumulative explained variance (CNN features)", xlabel="components", ylabel="variance")
    fig.tight_layout(); fig.savefig(os.path.join(out, "explained_variance.png"), dpi=130); plt.close(fig)

    sub = df[df.features.str.match(r"^(Original|PCA-)")].copy()
    sub["order"] = sub.dims
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    for name, g in sub.groupby("classifier"):
        g = g.sort_values("order")
        ax[0].plot(g.dims, g.accuracy, marker="o", label=name)
        ax[1].plot(g.dims, g.fit_s, marker="o", label=name)
        ax[2].plot(g.dims, g.predict_s, marker="o", label=name)
    ax[0].set(title="Accuracy vs dimensions", xlabel="dimensions", ylabel="test accuracy")
    ax[1].set(title="Training time vs dimensions", xlabel="dimensions", ylabel="seconds")
    ax[2].set(title="Prediction time vs dimensions", xlabel="dimensions", ylabel="seconds")
    for a in ax:
        a.set_xscale("log", base=2); a.legend()
    fig.tight_layout(); fig.savefig(os.path.join(out, "accuracy_time.png"), dpi=130); plt.close(fig)

    p2 = PCA(n_components=2).fit_transform(Str)
    raw = Xtr.reshape(len(Xtr), -1)
    r2 = PCA(n_components=2).fit_transform(raw)
    fig, ax = plt.subplots(1, 2, figsize=(12, 5))
    for a, Z, t in [(ax[0], r2, "PCA-2 of raw pixels"), (ax[1], p2, "PCA-2 of CNN features")]:
        sc = a.scatter(Z[:, 0], Z[:, 1], c=y, cmap="tab10", s=10)
        a.set_title(t)
    fig.colorbar(sc, ax=ax, label="digit")
    fig.savefig(os.path.join(out, "pca_2d.png"), dpi=130); plt.close(fig)
