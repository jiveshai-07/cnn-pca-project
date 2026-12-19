import base64
import json
import os
import re

import altair as alt
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from src.cnn import CNN, softmax
from src.pipeline import eval_clf, load_data, make_classifiers, run

ART = "artifacts"
INDIGO, VIOLET, TEAL, AMBER, ROSE = "#4f46e5", "#7c3aed", "#0d9488", "#f59e0b", "#e11d48"
CLF_SCALE = alt.Scale(domain=["Logistic Regression", "SVM (RBF)"], range=[INDIGO, TEAL])

st.set_page_config(page_title="CNN + PCA | Image Classification", page_icon="🧠", layout="wide")

plt.rcParams.update({
    "font.family": "sans-serif", "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#d1d5db", "axes.labelcolor": "#374151", "xtick.color": "#6b7280",
    "ytick.color": "#6b7280", "figure.facecolor": "none", "axes.facecolor": "none",
})

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
html { scroll-behavior: smooth; }
html, body, [class*="css"], .stMarkdown, button, input { font-family: 'Inter', sans-serif; }
.block-container { padding-top: 1.4rem; max-width: 1200px; }
#MainMenu, footer { visibility: hidden; }
header[data-testid="stHeader"] { background: transparent; }
section[data-testid="stSidebar"] { background: #ffffff; border-right: 1px solid #e5e7eb; }
@keyframes fadeUp { from { opacity: 0; transform: translateY(14px); } to { opacity: 1; transform: none; } }
@keyframes shimmer { 0% { background-position: 0% 50%; } 100% { background-position: 100% 50%; } }
.hero { background: linear-gradient(120deg, #1e1b4b, #4338ca, #7c3aed, #4338ca); background-size: 250% 250%; animation: fadeUp .6s ease both, shimmer 12s ease infinite alternate; color: #fff; padding: 2.2rem 2.4rem; border-radius: 22px; box-shadow: 0 22px 44px -22px rgba(67,56,202,.7); margin-bottom: 1.2rem; }
.hero h1 { color: #fff; font-size: 2.05rem; font-weight: 800; margin: 0 0 .5rem 0; letter-spacing: -.02em; line-height: 1.2; padding: 0; }
.hero p { color: #e0e7ff; margin: 0 0 1rem 0; font-size: 1.02rem; line-height: 1.55; max-width: 760px; }
.badge { display: inline-block; padding: .3rem .8rem; margin: 0 .4rem .4rem 0; border-radius: 999px; background: rgba(255,255,255,.14); border: 1px solid rgba(255,255,255,.25); font-size: .8rem; font-weight: 600; transition: all .25s ease; }
.badge:hover { background: rgba(255,255,255,.28); transform: translateY(-2px); }
.grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(190px, 1fr)); gap: 16px; margin: .6rem 0 1.1rem 0; }
.card { background: #fff; border: 1px solid #e5e7eb; border-radius: 16px; padding: 1.1rem 1.2rem; transition: transform .25s ease, box-shadow .25s ease, border-color .25s ease; animation: fadeUp .6s ease both; }
.card:hover { transform: translateY(-6px); box-shadow: 0 20px 32px -16px rgba(79,70,229,.4); border-color: #a5b4fc; }
.grid .card:nth-child(2) { animation-delay: .07s; } .grid .card:nth-child(3) { animation-delay: .14s; }
.grid .card:nth-child(4) { animation-delay: .21s; } .grid .card:nth-child(5) { animation-delay: .28s; }
.metric .label { font-size: .74rem; text-transform: uppercase; letter-spacing: .09em; color: #6b7280; font-weight: 700; }
.metric .value { font-size: 2rem; font-weight: 800; color: #312e81; line-height: 1.25; }
.metric .sub { font-size: .82rem; color: #6b7280; }
.step .num { width: 34px; height: 34px; border-radius: 50%; background: linear-gradient(120deg, #4f46e5, #7c3aed); color: #fff; font-weight: 700; display: flex; align-items: center; justify-content: center; margin-bottom: .6rem; transition: transform .3s ease; }
.step:hover .num { transform: rotate(360deg) scale(1.1); }
.step h4 { margin: 0 0 .25rem 0; font-size: 1rem; color: #111827; padding: 0; }
.step p { margin: 0; font-size: .86rem; color: #4b5563; line-height: 1.5; }
.callout { border-left: 4px solid #6366f1; background: #eef2ff; padding: .95rem 1.2rem; border-radius: 0 14px 14px 0; color: #312e81; margin: .5rem 0 1.1rem 0; transition: transform .25s ease, box-shadow .25s ease; animation: fadeUp .6s ease both; }
.callout:hover { transform: translateX(6px); box-shadow: 0 10px 20px -14px rgba(79,70,229,.6); }
.callout b.t { display: block; margin-bottom: .2rem; font-size: .95rem; }
.callout span { font-size: .9rem; line-height: 1.55; }
.callout.green { border-color: #10b981; background: #ecfdf5; color: #064e3b; }
.callout.amber { border-color: #f59e0b; background: #fffbeb; color: #78350f; }
.sec { font-size: 1.4rem; font-weight: 700; color: #111827; margin: 1.5rem 0 .15rem 0; letter-spacing: -.01em; }
.secsub { color: #6b7280; font-size: .92rem; margin-bottom: .8rem; }
.tbl { width: 100%; border-collapse: separate; border-spacing: 0; background: #fff; border: 1px solid #e5e7eb; border-radius: 16px; overflow: hidden; font-size: .88rem; }
.tbl th { background: #f3f4f6; text-align: left; padding: .7rem 1rem; color: #374151; font-weight: 700; }
.tbl td { padding: .65rem 1rem; border-top: 1px solid #f3f4f6; color: #374151; transition: background .2s ease; }
.tbl tr:hover td { background: #eef2ff; }
.tbl tr.hl td { background: #f5f3ff; font-weight: 600; color: #4338ca; }
.imgcard img { width: 100%; border-radius: 12px; transition: transform .4s ease; }
.imgcard:hover img { transform: scale(1.03); }
.imgcard .cap { font-size: .82rem; color: #6b7280; margin-top: .5rem; text-align: center; }
.stTabs [role="tablist"] { gap: 6px !important; }
.stTabs [role="tab"] { padding: 12px 24px !important; height: auto !important; border-radius: 12px 12px 0 0 !important; transition: background .2s ease, color .2s ease, transform .2s ease !important; }
.stTabs [role="tab"] p { font-weight: 600 !important; font-size: .98rem !important; margin: 0 !important; }
.stTabs [role="tab"]:hover { background: #eef2ff !important; color: #4338ca !important; transform: translateY(-2px); }
.stTabs [role="tab"]:hover p { color: #4338ca !important; }
.stTabs [role="tab"][aria-selected="true"] { background: #eef2ff !important; color: #4338ca !important; }
.stTabs [role="tab"][aria-selected="true"] p { color: #4338ca !important; font-weight: 700 !important; }
.stTabs [role="tabpanel"] { animation: fadeUp .5s ease both; padding-top: 1.2rem !important; }
.stButton > button, .stDownloadButton > button { border-radius: 12px; border: 1px solid #c7d2fe; background: #fff; color: #4338ca; font-weight: 600; transition: all .2s ease; }
.stButton > button:hover, .stDownloadButton > button:hover { transform: translateY(-2px); box-shadow: 0 12px 20px -12px rgba(79,70,229,.7); border-color: #4f46e5; background: #eef2ff; color: #3730a3; }
[data-testid="stVegaLiteChart"], [data-testid="stDataFrame"] { background: #fff; border: 1px solid #e5e7eb; border-radius: 16px; padding: 8px; transition: box-shadow .25s ease, border-color .25s ease; }
[data-testid="stVegaLiteChart"]:hover, [data-testid="stDataFrame"]:hover { box-shadow: 0 16px 28px -18px rgba(79,70,229,.5); border-color: #c7d2fe; }
.foot { text-align: center; color: #9ca3af; font-size: .8rem; margin: 2.2rem 0 .5rem 0; }
</style>
"""


def render(s):
    """Render HTML (newlines/indent collapsed so Markdown never treats it as a code block)."""
    st.markdown(re.sub(r"\s*\n\s*", " ", s.strip()), unsafe_allow_html=True)


def metric(label, value, sub=""):
    return f'<div class="card metric"><div class="label">{label}</div><div class="value">{value}</div><div class="sub">{sub}</div></div>'


def step(n, title, text):
    return f'<div class="card step"><div class="num">{n}</div><h4>{title}</h4><p>{text}</p></div>'


def grid(cards):
    render('<div class="grid">' + "".join(cards) + "</div>")


def callout(title, text, kind=""):
    render(f'<div class="callout {kind}"><b class="t">{title}</b><span>{text}</span></div>')


def section(title, sub=""):
    render(f'<div class="sec">{title}</div><div class="secsub">{sub}</div>')


@st.cache_data
def b64(path):
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode()


def image_card(path, caption):
    render(f'<div class="card imgcard"><img src="data:image/png;base64,{b64(path)}"/><div class="cap">{caption}</div></div>')


@st.cache_resource(show_spinner="Loading model and extracting CNN features...")
def load_everything():
    if not os.path.exists(f"{ART}/cnn_model.npz"):
        run(ART)
    net = CNN.load(f"{ART}/cnn_model.npz")
    Xtr, Xte, ytr, yte = load_data()
    Ftr, Fte = net.features(Xtr), net.features(Xte)
    scaler = StandardScaler().fit(Ftr)
    return net, Xtr, Xte, ytr, yte, scaler.transform(Ftr), scaler.transform(Fte), scaler


net, Xtr, Xte, ytr, yte, Str, Ste, scaler = load_everything()
results = pd.read_csv(f"{ART}/results.csv")
with open(f"{ART}/summary.json") as f:
    summary = json.load(f)
D = Str.shape[1]


@st.cache_resource
def fit_pca(k):
    return PCA(n_components=k, random_state=42).fit(Str)


@st.cache_resource
def fit_svm(k):
    return make_classifiers()["SVM (RBF)"].fit(fit_pca(k).transform(Str), ytr)


@st.cache_data
def variance_curve():
    return np.cumsum(PCA().fit(Str).explained_variance_ratio_)


@st.cache_data
def embeddings():
    raw = PCA(n_components=2, random_state=42).fit_transform(Xtr.reshape(len(Xtr), -1))
    cnn = PCA(n_components=2, random_state=42).fit_transform(Str)
    return raw, cnn, float(silhouette_score(raw, ytr)), float(silhouette_score(cnn, ytr))


def pick(label, clf):
    return results[(results.features == label) & (results.classifier == clf)].iloc[0]


base_svm, red_svm = pick("Original CNN", "SVM (RBF)"), pick("PCA (95% variance)", "SVM (RBF)")
base_lr, red_lr = pick("Original CNN", "Logistic Regression"), pick("PCA (95% variance)", "Logistic Regression")

render(CSS)

with st.sidebar:
    render("""
    <div class="card"><div class="label" style="font-size:.74rem;font-weight:700;letter-spacing:.09em;color:#6b7280">ABOUT</div>
    <h4 style="margin:.3rem 0 .5rem 0;color:#111827">CNN + PCA Study</h4>
    <p style="font-size:.86rem;color:#4b5563;line-height:1.55;margin:0">
    This app shows what happens when deep features from a CNN are compressed with PCA before classification.</p></div>
    """)
    render("""
    <div class="card" style="margin-top:12px"><div style="font-size:.74rem;font-weight:700;letter-spacing:.09em;color:#6b7280">HOW TO USE</div>
    <ol style="font-size:.86rem;color:#4b5563;line-height:1.7;padding-left:1.1rem;margin:.5rem 0 0 0">
    <li>Read <b>Overview</b> for the big picture</li><li>See the <b>CNN</b> that creates the features</li>
    <li>Play with the <b>PCA</b> slider</li><li>Check <b>Results</b> for the full comparison</li>
    <li>Try the <b>Live Demo</b></li></ol></div>
    """)
    st.download_button("⬇ Download results CSV", data=results.to_csv(index=False),
                       file_name="results.csv", mime="text/csv")

render(f"""
<div class="hero">
<h1>CNN Feature Extraction + PCA Dimensionality Reduction</h1>
<p>Does compressing deep image features hurt classification? This interactive study trains a convolutional
neural network, reduces its features with PCA and compares original vs reduced features on accuracy,
speed, memory and visualization.</p>
<span class="badge">🧠 CNN (NumPy)</span><span class="badge">📉 PCA</span>
<span class="badge">🎯 SVM</span><span class="badge">📈 Logistic Regression</span><span class="badge">🔢 10-class digits</span>
</div>
""")

tab1, tab2, tab3, tab4, tab5 = st.tabs(["🏠 Overview", "🧠 CNN", "📉 PCA", "⚖️ Results", "🔮 Live Demo"])

# ------------------------------------------------------------------ Overview
with tab1:
    grid([
        metric("Train images", summary["n_train"], "used to train CNN, PCA, classifiers"),
        metric("Test images", summary["n_test"], "never seen during training"),
        metric("CNN features", D, "dimensions per image"),
        metric("CNN accuracy", f"{summary['cnn_softmax_test_accuracy']:.1%}", "softmax output on test set"),
    ])
    callout("What is happening here?",
            "A CNN looks at each image and turns it into a list of numbers (a feature vector). "
            "That list can be long, so PCA squeezes it into fewer numbers while keeping as much information as possible. "
            "Then a simple classifier (SVM or Logistic Regression) predicts the digit from either the long or the short list. "
            "We compare both to see what dimensionality reduction really costs, or saves.")
    section("The pipeline", "Hover over each step to see what it does.")
    grid([
        step(1, "Input image", "8x8 grayscale handwritten digit (0-9). Pixel values are scaled to the range 0 to 1."),
        step(2, "CNN features", f"Convolution layers detect strokes and shapes. The dense layer outputs a {D}-number summary of the image."),
        step(3, "Standardize + PCA", "Features are centred and scaled, then PCA keeps only the directions that carry the most variance."),
        step(4, "Classifier", "SVM and Logistic Regression are trained on the original and on the reduced features."),
        step(5, "Compare", "Accuracy, training time, prediction time, memory and 2-D visualization quality are compared."),
    ])
    callout("Headline result",
            f"PCA kept <b>95% of the variance</b> using only <b>{int(red_svm.dims)} of {D}</b> dimensions "
            f"({D / red_svm.dims:.1f}x smaller). SVM accuracy went from <b>{base_svm.accuracy:.2%}</b> to "
            f"<b>{red_svm.accuracy:.2%}</b> and Logistic Regression from <b>{base_lr.accuracy:.2%}</b> to "
            f"<b>{red_lr.accuracy:.2%}</b>.", "green")
    section("The dataset", "Two examples of every class from the training set.")
    fig, axes = plt.subplots(2, 10, figsize=(11, 2.5))
    for d in range(10):
        for r, i in enumerate(np.where(ytr == d)[0][:2]):
            axes[r, d].imshow(Xtr[i, 0], cmap="Purples"); axes[r, d].axis("off")
            if r == 0:
                axes[r, d].set_title(f"digit {d}", fontsize=9, color="#4b5563")
    fig.tight_layout()
    st.pyplot(fig); plt.close(fig)

# ------------------------------------------------------------------ CNN
with tab2:
    callout("What is happening here?",
            "The CNN learns by looking at the training images many times (epochs). Each time it compares its guess to the true digit, "
            "measures the error (loss) and adjusts its filters to do better. After training, we stop using the final guess and instead "
            f"read the {D}-number vector from the second-last layer. These are the <b>extracted features</b>.")
    section("Network architecture", "The highlighted layer is where features are extracted.")
    layers = [
        ("Input", "1 x 8 x 8", "Grayscale digit scaled to 0-1"),
        ("Conv 3x3 (8 filters) + ReLU", "8 x 8 x 8", "Detects edges and strokes"),
        ("Max-pool 2x2", "8 x 4 x 4", "Keeps strongest responses, halves the size"),
        ("Conv 3x3 (16 filters) + ReLU", "16 x 4 x 4", "Combines strokes into shapes"),
        ("Flatten", "256", "Last convolutional features"),
        ("Dense 128 + ReLU", "128", "FEATURE VECTOR used for PCA and classifiers"),
        ("Dense 10 + softmax", "10", "Class probabilities (CNN's own prediction)"),
    ]
    rows = "".join(f'<tr class="{"hl" if l[0].startswith("Dense 128") else ""}"><td>{l[0]}</td><td>{l[1]}</td><td>{l[2]}</td></tr>' for l in layers)
    render(f'<table class="tbl"><tr><th>Layer</th><th>Output shape</th><th>What it does</th></tr>{rows}</table>')

    section("Training progress", "Hover over the lines to read exact values.")
    h = pd.DataFrame(summary["history"])
    c1, c2 = st.columns(2)
    loss_chart = alt.Chart(h).mark_line(point=True, color=ROSE, strokeWidth=2.5).encode(
        x=alt.X("epoch:Q", title="Epoch"), y=alt.Y("loss:Q", title="Training loss"),
        tooltip=["epoch:Q", alt.Tooltip("loss:Q", format=".4f")]).properties(height=300, title="Loss goes down as the CNN learns").interactive()
    hm = h.melt(id_vars="epoch", value_vars=["train_acc", "test_acc"], var_name="split", value_name="accuracy")
    hm["split"] = hm["split"].map({"train_acc": "Train", "test_acc": "Test"})
    acc_chart = alt.Chart(hm).mark_line(point=True, strokeWidth=2.5).encode(
        x=alt.X("epoch:Q", title="Epoch"), y=alt.Y("accuracy:Q", title="Accuracy", scale=alt.Scale(domain=[0.5, 1.0])),
        color=alt.Color("split:N", scale=alt.Scale(domain=["Train", "Test"], range=[INDIGO, TEAL]), legend=alt.Legend(orient="bottom", title=None)),
        tooltip=["epoch:Q", "split:N", alt.Tooltip("accuracy:Q", format=".2%")]).properties(height=300, title="Accuracy rises").interactive()
    with c1:
        st.altair_chart(loss_chart)
    with c2:
        st.altair_chart(acc_chart)
    callout("How to read this",
            "Falling loss means fewer mistakes on training data. If test accuracy stays close to train accuracy, the model generalises well.")

# ------------------------------------------------------------------ PCA
with tab3:
    callout("What is happening here?",
            f"Each image is now a point in {D}-dimensional space. PCA finds new axes (principal components) ordered by how much the data varies along them. "
            "Keeping only the first k axes compresses the data. Use the slider to choose k and watch accuracy and compression change instantly.")
    section("Choose the number of components", "Everything below re-computes live.")
    k = st.slider("PCA components (k)", 2, D, 17)
    pca = fit_pca(k)
    Ptr, Pte = pca.transform(Str), pca.transform(Ste)
    ev = {}
    for name, clf in make_classifiers().items():
        ev[name], _ = eval_clf(clf, Ptr, ytr, Pte, yte)
    var_kept = pca.explained_variance_ratio_.sum()
    grid([
        metric("Variance kept", f"{var_kept:.1%}", f"{k} of {D} components"),
        metric("SVM accuracy", f"{ev['SVM (RBF)']['accuracy']:.2%}", f"original: {base_svm.accuracy:.2%}"),
        metric("Logistic Reg. accuracy", f"{ev['Logistic Regression']['accuracy']:.2%}", f"original: {base_lr.accuracy:.2%}"),
        metric("Compression", f"{D / k:.1f}x", f"{D} to {k} dimensions"),
    ])
    cum = variance_curve()
    vdf = pd.DataFrame({"components": np.arange(1, len(cum) + 1), "variance": cum})
    line = alt.Chart(vdf).mark_line(point=True, color=INDIGO, strokeWidth=2.5).encode(
        x=alt.X("components:Q", title="Number of components"),
        y=alt.Y("variance:Q", title="Cumulative explained variance", scale=alt.Scale(domain=[0, 1.02])),
        tooltip=["components:Q", alt.Tooltip("variance:Q", format=".2%")])
    r95 = alt.Chart(pd.DataFrame({"y": [0.95]})).mark_rule(strokeDash=[6, 4], color="#9ca3af").encode(y="y:Q")
    rk = alt.Chart(pd.DataFrame({"x": [k]})).mark_rule(color=ROSE, strokeWidth=2).encode(x="x:Q")
    st.altair_chart((line + r95 + rk).properties(height=320, title="How much information do the first k components keep? (red = your k, dashed = 95%)"))

    section("2-D visualization", "Drag to pan and scroll to zoom. Hover a point to see its digit.")
    raw2, cnn2, s_raw, s_cnn = embeddings()

    def scatter(Z, title):
        df = pd.DataFrame({"PC1": Z[:, 0], "PC2": Z[:, 1], "digit": ytr.astype(str)})
        return alt.Chart(df).mark_circle(size=42, opacity=.8).encode(
            x="PC1:Q", y="PC2:Q", color=alt.Color("digit:N", scale=alt.Scale(scheme="tableau10"), legend=alt.Legend(title="Digit")),
            tooltip=["digit:N"]).properties(height=380, title=title).interactive()

    c1, c2 = st.columns(2)
    with c1:
        st.altair_chart(scatter(raw2, f"PCA-2 of raw pixels (silhouette {s_raw:.2f})"))
    with c2:
        st.altair_chart(scatter(cnn2, f"PCA-2 of CNN features (silhouette {s_cnn:.2f})"))
    callout("How to read this",
            "Each dot is one image, coloured by its true digit. Clearer colour groups mean the classes are easier to tell apart. "
            "The silhouette score measures this: higher is better, 1 is perfect separation.")

# ------------------------------------------------------------------ Results
with tab4:
    callout("What is happening here?",
            "Every row below is one experiment: a feature type (original or PCA with k components) combined with a classifier. "
            "All were trained on the same training set and tested on the same unseen test images.")
    show = results.copy()
    show["Variance kept"] = (show.explained_variance * 100).round(2)
    show["Accuracy"] = show.accuracy.round(4)
    show["Macro-F1"] = show.macro_f1.round(4)
    show["Train (ms)"] = (show.fit_s * 1000).round(2)
    show["Predict (ms)"] = (show.predict_s * 1000).round(2)
    show["Memory (KB)"] = show.feature_matrix_kb.round(1)
    show = show.rename(columns={"features": "Features", "classifier": "Classifier", "dims": "Dims"})
    st.dataframe(show[["Features", "Classifier", "Dims", "Variance kept", "Accuracy", "Macro-F1", "Train (ms)", "Predict (ms)", "Memory (KB)"]],
                 hide_index=True,
                 column_config={"Accuracy": st.column_config.ProgressColumn("Accuracy", min_value=0.0, max_value=1.0, format="%.4f")})

    sub = results[results.features.str.match(r"^(Original|PCA-)")].copy()
    sub["ms_fit"], sub["ms_pred"] = sub.fit_s * 1000, sub.predict_s * 1000
    xax = alt.X("dims:Q", title="Dimensions (log scale)", scale=alt.Scale(type="log", base=2), axis=alt.Axis(values=[2, 4, 8, 16, 32, 64, 128]))
    col = alt.Color("classifier:N", scale=CLF_SCALE, legend=alt.Legend(orient="bottom", title=None))

    def trend(y, title, ytitle, fmt, domain=None):
        yy = alt.Y(f"{y}:Q", title=ytitle, scale=alt.Scale(domain=domain) if domain else alt.Scale(zero=False))
        return alt.Chart(sub).mark_line(point=alt.OverlayMarkDef(size=70), strokeWidth=2.5).encode(
            x=xax, y=yy, color=col,
            tooltip=["features:N", "classifier:N", "dims:Q", alt.Tooltip(f"{y}:Q", format=fmt)]).properties(height=290, title=title).interactive()

    section("Effect on classification accuracy", "Hover to see which setting each point represents.")
    st.altair_chart(trend("accuracy", "Accuracy vs number of dimensions", "Test accuracy", ".2%", [0.55, 1.0]))
    section("Effect on computational requirements")
    c1, c2, c3 = st.columns(3)
    with c1:
        st.altair_chart(trend("ms_fit", "Training time", "ms", ".2f"))
    with c2:
        st.altair_chart(trend("ms_pred", "Prediction time", "ms", ".2f"))
    with c3:
        st.altair_chart(trend("feature_matrix_kb", "Feature memory", "KB", ".1f"))
    callout("Note on timing",
            "This dataset is tiny, so times are only a few milliseconds and can fluctuate between runs. Memory is exact. "
            "On larger datasets the time savings from fewer dimensions grow much bigger.", "amber")

    section("Summary of the analysis")
    s_better = s_cnn > s_raw
    grid([
        metric("Accuracy", f"{(red_svm.accuracy - base_svm.accuracy) * 100:+.2f} pts",
               f"SVM: {base_svm.accuracy:.2%} to {red_svm.accuracy:.2%} at 95% variance"),
        metric("Memory", f"{base_svm.feature_matrix_kb / red_svm.feature_matrix_kb:.1f}x less",
               f"{base_svm.feature_matrix_kb:.0f} KB to {red_svm.feature_matrix_kb:.0f} KB"),
        metric("SVM training", f"{base_svm.fit_s * 1000:.1f} to {red_svm.fit_s * 1000:.1f} ms",
               f"prediction {base_svm.predict_s * 1000:.1f} to {red_svm.predict_s * 1000:.1f} ms"),
        metric("2-D separation", f"{s_cnn:.2f} vs {s_raw:.2f}",
               f"CNN features separate classes {'more' if s_better else 'less'} clearly than raw pixels"),
    ])
    c1, c2 = st.columns(2)
    with c1:
        image_card(f"{ART}/confusion_matrix.png", "Confusion matrix: SVM on original CNN features")

# ------------------------------------------------------------------ Live demo
with tab5:
    callout("What is happening here?",
            "Pick any test image. We send it through every stage of the pipeline and show what each stage produces, "
            "so you can see the same image being turned into a prediction.")
    if "idx" not in st.session_state:
        st.session_state.idx = 0
    cA, cB = st.columns([1, 3])
    with cA:
        if st.button("🎲 Random image"):
            st.session_state.idx = int(np.random.randint(len(Xte)))
    with cB:
        idx = st.slider("Test image index", 0, len(Xte) - 1, key="idx")
    k2 = st.slider("PCA components used by the SVM", 2, 64, 16, key="k2")

    img = Xte[idx:idx + 1]
    probs = softmax(net.logits(img))[0]
    feat = scaler.transform(net.features(img))
    z = fit_pca(k2).transform(feat)
    cnn_pred = int(probs.argmax())
    svm_pred = int(fit_svm(k2).predict(z)[0])
    true = int(yte[idx])

    c1, c2 = st.columns([1, 2])
    with c1:
        fig, ax = plt.subplots(figsize=(3, 3))
        ax.imshow(img[0, 0], cmap="Purples"); ax.axis("off")
        st.pyplot(fig); plt.close(fig)
    with c2:
        grid([
            metric("True label", true),
            metric("CNN prediction", cnn_pred, "correct" if cnn_pred == true else "wrong"),
            metric(f"CNN + PCA-{k2} + SVM", svm_pred, "correct" if svm_pred == true else "wrong"),
        ])

    section("Journey of this image through the pipeline")
    grid([
        step(1, "Image", "1 x 8 x 8 pixels"),
        step(2, "Conv + ReLU + Pool", "8 feature maps (shown below) highlight strokes"),
        step(3, "CNN features", f"{D} numbers describe the image"),
        step(4, "PCA", f"Compressed to {k2} numbers"),
        step(5, "SVM decision", f"Predicts digit {svm_pred}"),
    ])
    maps = net.conv1_maps(img)[0]
    fig, axes = plt.subplots(1, 8, figsize=(11, 1.7))
    for i in range(8):
        axes[i].imshow(maps[i], cmap="magma"); axes[i].axis("off"); axes[i].set_title(f"filter {i + 1}", fontsize=8, color="#4b5563")
    fig.tight_layout()
    st.pyplot(fig); plt.close(fig)
    st.caption("Feature maps from the first convolution layer: each filter responds to a different pattern in the image.")

    pdf = pd.DataFrame({"digit": [str(i) for i in range(10)], "probability": probs, "is_pred": [bool(i == cnn_pred) for i in range(10)]})
    st.altair_chart(alt.Chart(pdf).mark_bar(cornerRadiusTopLeft=6, cornerRadiusTopRight=6).encode(
        x=alt.X("digit:N", title="Digit", axis=alt.Axis(labelAngle=0)), y=alt.Y("probability:Q", title="CNN confidence", scale=alt.Scale(domain=[0, 1])),
        color=alt.condition("datum.is_pred", alt.value(INDIGO), alt.value("#c7d2fe")),
        tooltip=["digit:N", alt.Tooltip("probability:Q", format=".2%")]).properties(height=260, title="CNN softmax confidence per digit"))

render('<div class="foot">MSc AI project | CNN feature extraction with PCA dimensionality reduction</div>')
