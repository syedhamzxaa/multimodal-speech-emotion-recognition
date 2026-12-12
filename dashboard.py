"""Interactive dashboard: try the models and explore the results.

    python -m streamlit run dashboard.py
"""
import tempfile
import warnings
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

# src is imported before transformers so the model cache location gets set
from src.audio.features import load_wav
from src.dashboard import data
from src.dashboard.space3d import project_3d, viewer_html
from src.dashboard.style import (CSS, EMOTION_COLOURS, MODEL_COLOURS, hero, prediction_cards,
                                 stat_cards)
from src.data.loading import load_features
from src.data.prepare import video_to_wav
from src.inference import load_bundle, predict_emotion, scale
from src.text.cleaning import clean_text
from src.utils import load_config, resolve
from src.visualization.plots import MODEL_NAMES, MODEL_ORDER

warnings.filterwarnings("ignore", message="Support for mismatched")

CFG = load_config()
LABELS = CFG["labels"]
SR = CFG["audio"]["sample_rate"]
RESULTS = resolve(CFG["paths"]["results_dir"])
PROCESSED = resolve(CFG["paths"]["processed_dir"])
BUNDLE_PATH = resolve(CFG["paths"]["checkpoint_dir"]) / "demo.pt"

BLUE = "#338ced"
DEMO_NAMES = {"text": "Text only", "audio": "Audio only", "gated": "Text + audio"}


# ---------- cached loading ----------

@st.cache_resource(show_spinner="Loading the trained classifiers...")
def get_bundle(path, modified):
    return load_bundle(path)


@st.cache_resource(show_spinner="Loading DistilBERT...")
def get_text_encoder():
    from src.text.embed import load_encoder
    return load_encoder(CFG["text"]["model_name"])


@st.cache_resource(show_spinner="Loading WavLM...")
def get_audio_encoder():
    from src.audio.wavlm import load_wavlm
    return load_wavlm()


@st.cache_data
def get_scores():
    return data.load_scores(RESULTS / "fusion")


@st.cache_data
def get_run(fraction, seed):
    return data.load_run(RESULTS / "fusion", fraction, seed)


@st.cache_data(show_spinner="Running the models on the test set...")
def get_predictions(modified):
    bundle = get_bundle(BUNDLE_PATH, modified)
    feats = load_features("test", ("text_emb", "wavlm"))
    meta = pd.read_csv(PROCESSED / "features" / "test_meta.csv")
    audio = feats["wavlm"][:, bundle["layer"]].astype(np.float32)
    return data.predictions_table(meta, feats["text_emb"], audio, bundle)


@st.cache_data(show_spinner="Building the 3D map...")
def get_map(space, modified):
    """3D coordinates of every test clip in the chosen feature space."""
    bundle = get_bundle(BUNDLE_PATH, modified)
    feats = load_features("test", ("text_emb", "wavlm"))
    t = scale(feats["text_emb"], bundle["scalers"]["text"])
    a = scale(feats["wavlm"][:, bundle["layer"]].astype(np.float32), bundle["scalers"]["audio"])
    if space == "text":
        return project_3d(t)
    if space == "audio":
        return project_3d(a)
    import torch
    with torch.no_grad():       # what the gated model sees just before it decides
        gate, tp, ap = bundle["models"]["gated"].gate_values(
            torch.from_numpy(np.concatenate([t, a], axis=1)))
        fused = gate * tp + (1 - gate) * ap
    return project_3d(fused.numpy())


def have_test_features():
    folder = PROCESSED / "features"
    return all((folder / f"test_{n}").exists()
               for n in ("meta.csv", "text_emb.npy", "wavlm.npy"))


def clip_path(clip_id):
    return PROCESSED / "wav" / "test" / f"{clip_id}.wav"


# ---------- model input ----------

def text_vector(text):
    from src.text.embed import embed_texts
    tokenizer, model = get_text_encoder()
    return embed_texts([clean_text(text)], tokenizer, model, CFG["text"]["max_length"])[0]


def audio_vector(raw_bytes, suffix, layer):
    """WavLM vector for an uploaded or recorded file, or None if unreadable."""
    from src.audio.wavlm import wavlm_layer_means
    cache = resolve(".cache")
    cache.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=cache) as tmp:
        source, wav = Path(tmp) / f"input{suffix}", Path(tmp) / "converted.wav"
        source.write_bytes(raw_bytes)
        if not video_to_wav(source, wav, SR):
            return None
        y = load_wav(wav, SR, CFG["audio"]["max_seconds"])
    if len(y) < SR // 10:          # less than 0.1 s of sound
        return None
    extractor, model = get_audio_encoder()
    return wavlm_layer_means(y, extractor, model, SR)[layer]


# ---------- charts ----------

def heatmap(df, x, y, value, x_sort, y_sort, fmt, tooltip, height=320):
    base = alt.Chart(df).encode(
        x=alt.X(f"{x}:N", sort=x_sort, title=x, axis=alt.Axis(labelAngle=-40)),
        y=alt.Y(f"{y}:N", sort=y_sort, title=None))
    cells = base.mark_rect().encode(
        color=alt.Color(f"{value}:Q", scale=alt.Scale(range=["#1a2143", "#338ced", "#b7dbff"]), legend=None),
        tooltip=tooltip)
    threshold = df[value].max() * 0.7          # dark text on the bright cells
    words = base.mark_text(fontSize=12).encode(
        text=alt.Text(f"{value}:Q", format=fmt),
        color=alt.condition(alt.datum[value] > threshold,
                            alt.value("#0d1020"), alt.value("white")))
    return (cells + words).properties(height=height)


# ---------- pages ----------

def page_try():
    st.header("Try it")
    if not BUNDLE_PATH.exists():
        st.info("The demo models are not trained yet. Run `python -m scripts.train_demo` first.")
        return
    modified = BUNDLE_PATH.stat().st_mtime
    bundle = get_bundle(BUNDLE_PATH, modified)

    sources = ["Upload a file", "Record with the microphone"]
    if have_test_features() and (PROCESSED / "wav" / "test").exists():
        sources.insert(0, "MELD test clip")
    source = st.radio("Input", sources, horizontal=True)

    raw, suffix, truth, text = None, ".wav", None, ""
    if source == "MELD test clip":
        clips = get_predictions(modified)
        if st.button("Pick another random clip") or "clip" not in st.session_state:
            st.session_state.clip = int(np.random.randint(len(clips)))
        row = clips.iloc[st.session_state.clip]
        text, truth = clean_text(row["text"]), row["emotion"]
        path = clip_path(row["id"])
        st.markdown(f"**Said:** {text}")
        st.audio(str(path))
        raw = path.read_bytes()
    else:
        if source == "Upload a file":
            file = st.file_uploader("Audio or video file (only the first 6 seconds are used)",
                                    type=["wav", "mp3", "m4a", "mp4", "flac", "ogg"])
            if file is not None:
                raw, suffix = file.getvalue(), Path(file.name).suffix.lower()
                st.audio(raw)
        else:
            file = st.audio_input("Record one sentence")
            if file is not None:
                raw = file.getvalue()
        text = st.text_input("Type the words that were said (optional if you give audio)")

    if raw is None and not text.strip():
        st.caption("Give some audio, the words, or both.")
        return
    if source != "MELD test clip" and not st.button("Predict", type="primary"):
        return

    with st.spinner("Thinking..."):
        t = text_vector(text) if text.strip() else None
        a = None
        if raw is not None:
            a = audio_vector(raw, suffix, bundle["layer"])
            if a is None:
                st.error("That file has no sound I can read.")
                return
        probs, gate = predict_emotion(bundle, text_vec=t, audio_vec=a)

    st.html(prediction_cards(
        [(DEMO_NAMES[n], p) for n, p in probs.items()], LABELS))
    if gate is not None:
        st.write(f"Gate towards text: **{gate:.2f}** (1 means only text, 0 means only audio).")
    if truth:
        st.write(f"Correct answer: **{truth}**")
    st.caption("The models learned from acted sitcom dialogue and are wrong quite often.")


def page_overview():
    st.html(hero("Speech Emotion Recognition",
                       "What was said, and how it was said: seven emotions from text and audio "
                       "on the MELD dataset."))
    summary = data.summarise(get_scores())
    full = summary[summary.fraction == 1.0].set_index("model")["macro_f1_mean"]
    matrix = get_run(1.0, 42)["text"]["test"]["confusion_matrix"]
    st.html(stat_cards([
        ("Gated fusion", f"{full['gated']:.3f}", "test macro-F1, mean of 3 seeds", "#e24d8b"),
        ("Text only", f"{full['text']:.3f}", "test macro-F1, mean of 3 seeds", "#338ced"),
        ("Audio only", f"{full['audio']:.3f}", "test macro-F1, mean of 3 seeds", "#e76624"),
        ("Test clips", f"{sum(map(sum, matrix)):,}", "7 emotions, very unbalanced", "#00a888"),
    ]))
    st.html(stat_cards([
        ("Step 1", "Encode", "DistilBERT reads the words, WavLM listens to the clip", "#9887ef"),
        ("Step 2", "Fuse", "Early, late or gated fusion combines the two", "#338ced"),
        ("Step 3", "Predict", "A small network picks one of seven emotions", "#00a888"),
    ]))
    st.info(f"Adding audio raised macro-F1 by {full['gated'] - full['text']:.3f} over text alone. "
            "That is small compared with the variation between runs, so it is not a proven gain.")


def page_map():
    st.header("3D emotion map")
    if not (BUNDLE_PATH.exists() and have_test_features()):
        st.info("This page needs the prepared MELD features and the demo models "
                "(see the README).")
        return
    modified = BUNDLE_PATH.stat().st_mtime
    spaces = {"Text + audio (gated model)": "gated", "Text only": "text", "Audio only": "audio"}
    left, right = st.columns(2)
    space = spaces[left.selectbox("Features", list(spaces))]
    colour_by = right.selectbox("Colour by", ["True emotion", "Predicted emotion"])

    table = get_predictions(modified)
    points, kept = get_map(space, modified)
    groups = table["emotion"] if colour_by == "True emotion" else table[f"{space}_pred"]
    st.iframe(viewer_html(points, groups, table["text"].map(clean_text), EMOTION_COLOURS),
              height=600)
    st.caption(f"Each point is one test clip. The three axes come from PCA and keep {kept:.0%} "
               "of the variation, so points that overlap here may be separate in the full space.")


def page_compare():
    st.header("Model comparison")
    scores = get_scores()
    summary = data.summarise(scores)
    metric_names = {"Macro-F1": "macro_f1", "Weighted-F1": "weighted_f1", "Accuracy": "accuracy"}
    left, right = st.columns(2)
    metric = metric_names[left.selectbox("Metric", list(metric_names))]
    fraction = right.select_slider("Training data used", sorted(summary["fraction"].unique()),
                                   value=1.0, format_func=lambda f: f"{f:.0%}")
    mean, std = f"{metric}_mean", f"{metric}_std"

    now = summary[summary.fraction == fraction].copy()
    now["low"], now["high"] = now[mean] - now[std], now[mean] + now[std]
    order = [MODEL_NAMES[m] for m in MODEL_ORDER]
    tips = ["name", alt.Tooltip(f"{mean}:Q", format=".3f", title="mean"),
            alt.Tooltip(f"{std}:Q", format=".3f", title="std")]
    base = alt.Chart(now).encode(x=alt.X("name:N", sort=order, title=None,
                                         axis=alt.Axis(labelAngle=0)))
    bars = base.mark_bar(cornerRadiusEnd=6, size=46).encode(
        y=alt.Y(f"{mean}:Q", title="test score"), tooltip=tips,
        color=alt.Color("name:N", legend=None,
                        scale=alt.Scale(domain=order, range=MODEL_COLOURS)))
    errors = base.mark_rule(strokeWidth=2, color="white").encode(y="low:Q", y2="high:Q")
    st.altair_chart((bars + errors).properties(height=320), width="stretch")
    st.caption("Lines show one standard deviation over 3 seeds.")

    st.subheader("Effect of the amount of training data")
    colour = alt.Color("name:N", sort=order, title=None,
                       scale=alt.Scale(domain=order, range=MODEL_COLOURS),
                       legend=alt.Legend(orient="top"))
    lines = alt.Chart(summary).mark_line(point=alt.OverlayMarkDef(size=70), strokeWidth=2).encode(
        x=alt.X("fraction:Q", title="training data used", axis=alt.Axis(format="%")),
        y=alt.Y(f"{mean}:Q", title="test score", scale=alt.Scale(zero=False)),
        color=colour,
        tooltip=["name", alt.Tooltip("fraction:Q", format=".0%"),
                 alt.Tooltip(f"{mean}:Q", format=".3f", title="mean"),
                 alt.Tooltip(f"{std}:Q", format=".3f", title="std")])
    st.altair_chart(lines.properties(height=340), width="stretch")

    with st.expander("Show as a table"):
        table = summary.assign(value=summary[mean].map("{:.3f}".format) + " ± "
                               + summary[std].map("{:.3f}".format))
        table = table.pivot(index="fraction", columns="name", values="value")[order]
        table.index = [f"{f:.0%}" for f in table.index]
        st.dataframe(table, width="stretch")


def page_emotions():
    st.header("Results by emotion")
    scores = get_scores()
    fractions = sorted(scores["fraction"].unique())
    seeds = sorted(int(s) for s in scores["seed"].unique())
    fraction = st.select_slider("Training data used", fractions, value=1.0,
                                format_func=lambda f: f"{f:.0%}")
    runs = [get_run(fraction, s) for s in seeds]

    st.subheader("F1 for each emotion (mean over seeds)")
    table = data.per_class_table(runs, LABELS)
    order = [MODEL_NAMES[m] for m in MODEL_ORDER]
    st.altair_chart(heatmap(table, "emotion", "name", "f1", LABELS, order, ".2f",
                            ["name", "emotion", alt.Tooltip("f1:Q", format=".3f")], 260),
                    width="stretch")

    st.subheader("Confusion matrix")
    left, right = st.columns(2)
    model = left.selectbox("Model", MODEL_ORDER, index=4, format_func=MODEL_NAMES.get)
    seed = right.selectbox("Seed", seeds)
    cm = data.confusion_table(get_run(fraction, seed)[model]["test"]["confusion_matrix"], LABELS)
    st.altair_chart(heatmap(cm, "predicted", "true", "share", LABELS, LABELS, ".0%",
                            ["true", "predicted", "count", alt.Tooltip("share:Q", format=".1%")],
                            380), width="stretch")
    st.caption("Each row is a true emotion and adds up to 100%.")


def page_training():
    st.header("Training curves")
    scores = get_scores()
    left, middle, right = st.columns(3)
    model = left.selectbox("Model", ["text", "audio", "early", "gated"], index=3,
                           format_func=MODEL_NAMES.get)
    fraction = middle.selectbox("Training data used", sorted(scores["fraction"].unique(),
                                                            reverse=True),
                                format_func=lambda f: f"{f:.0%}")
    seed = right.selectbox("Seed", sorted(int(s) for s in scores["seed"].unique()))
    history = data.history_table(get_run(fraction, seed), model)

    loss = history.melt("epoch", ["train_loss", "dev_loss"], "split", "loss")
    loss["split"] = loss["split"].str.replace("_loss", "")
    left, right = st.columns(2)
    x = alt.X("epoch:O", axis=alt.Axis(labelAngle=0))
    left.altair_chart(alt.Chart(loss).mark_line(point=True, strokeWidth=2).encode(
        x=x, y=alt.Y("loss:Q", scale=alt.Scale(zero=False)),
        color=alt.Color("split:N", title=None, legend=alt.Legend(orient="top"),
                        scale=alt.Scale(domain=["train", "dev"], range=MODEL_COLOURS[:2])),
        tooltip=["split", "epoch", alt.Tooltip("loss:Q", format=".3f")],
    ).properties(title="Loss", height=300), width="stretch")
    right.altair_chart(alt.Chart(history).mark_line(point=True, strokeWidth=2, color=BLUE).encode(
        x=x, y=alt.Y("dev_macro_f1:Q", title="macro-F1", scale=alt.Scale(zero=False)),
        tooltip=["epoch", alt.Tooltip("dev_macro_f1:Q", format=".3f")],
    ).properties(title="Dev macro-F1", height=300), width="stretch")
    st.caption("Training stops when dev macro-F1 has not improved for 5 epochs, and the best "
               "epoch is kept. A dev loss that rises while train loss falls is over-fitting.")


def page_errors():
    st.header("Explore test predictions")
    if not (BUNDLE_PATH.exists() and have_test_features()):
        st.info("This page needs the prepared MELD features and the demo models "
                "(see the README).")
        return
    table = get_predictions(BUNDLE_PATH.stat().st_mtime)

    a, b, c = st.columns(3)
    model = a.selectbox("Model", list(DEMO_NAMES), index=2, format_func=DEMO_NAMES.get)
    true = b.selectbox("True emotion", ["all"] + LABELS)
    outcome = c.selectbox("Outcome", ["all", "correct", "wrong"])
    search = st.text_input("Search in the transcript")

    view = table.assign(text=table["text"].map(clean_text))
    correct = view[f"{model}_pred"] == view["emotion"]
    keep = pd.Series(True, index=view.index)
    if true != "all":
        keep &= view["emotion"] == true
    if outcome != "all":
        keep &= correct == (outcome == "correct")
    if search:
        keep &= view["text"].str.contains(search, case=False, regex=False)
    view = view[keep]

    st.write(f"{len(view)} clips, {correct[keep].mean():.0%} correct." if len(view)
             else "No clips match these filters.")
    if not len(view):
        return
    shown = view[["id", "text", "emotion", f"{model}_pred", f"{model}_conf"]].rename(columns={
        "emotion": "true", f"{model}_pred": "predicted", f"{model}_conf": "confidence"})
    event = st.dataframe(shown, hide_index=True, width="stretch", on_select="rerun",
                         selection_mode="single-row",
                         column_config={"confidence": st.column_config.NumberColumn(format="percent")})
    rows = event.selection.rows
    if rows and rows[0] < len(view):
        row = view.iloc[rows[0]]
        st.markdown(f"**{row['id']}:** {row['text']}")
        if clip_path(row["id"]).exists():
            st.audio(str(clip_path(row["id"])))
        st.write("  |  ".join(f"{DEMO_NAMES[m]}: {row[f'{m}_pred']} ({row[f'{m}_conf']:.0%})"
                              for m in DEMO_NAMES) + f"  |  true: {row['emotion']}")
    else:
        st.caption("Click the box at the left of a row to listen to it.")


def page_dataset():
    st.header("Dataset")
    st.write("MELD: utterances from the TV show Friends, labelled with 7 emotions.")
    counts = data.class_counts(PROCESSED)
    if counts is None:
        st.info("The MELD data is not prepared on this computer (see the README).")
        return
    split = st.radio("Split", data.SPLITS, horizontal=True)
    part = counts[counts.split == split]
    st.metric("Utterances", f"{part['count'].sum():,}")
    chart = alt.Chart(part).mark_bar(cornerRadiusEnd=6).encode(
        color=alt.Color("emotion:N", legend=None, scale=alt.Scale(
            domain=list(EMOTION_COLOURS), range=list(EMOTION_COLOURS.values()))),
        y=alt.Y("emotion:N", sort="-x", title=None),
        x=alt.X("count:Q", title="utterances"),
        tooltip=["emotion", "count", alt.Tooltip("share:Q", format=".1%")])
    st.altair_chart(chart.properties(height=280), width="stretch")
    st.caption("The classes are very unbalanced, so macro-F1 is the main metric.")


# page name -> (function, sidebar icon)
PAGES = {
    "Overview": (page_overview, "home"),
    "Try it": (page_try, "mic"),
    "3D emotion map": (page_map, "view_in_ar"),
    "Model comparison": (page_compare, "bar_chart"),
    "By emotion": (page_emotions, "grid_on"),
    "Training curves": (page_training, "show_chart"),
    "Test predictions": (page_errors, "search"),
    "Dataset": (page_dataset, "database"),
}


def main():
    st.set_page_config(page_title="Speech emotion recognition",
                       page_icon=":material/graphic_eq:", layout="wide")
    st.html(CSS)
    st.sidebar.title(":material/graphic_eq: Emotion AI")
    wanted = st.query_params.get("page")          # lets a link open a page directly
    start = list(PAGES).index(wanted) if wanted in PAGES else 0
    choice = st.sidebar.radio("Page", list(PAGES), index=start, label_visibility="collapsed",
                              format_func=lambda n: f":material/{PAGES[n][1]}: {n}")
    PAGES[choice][0]()


main()
