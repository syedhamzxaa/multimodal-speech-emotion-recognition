import numpy as np
import pandas as pd

from src.dashboard.space3d import project_3d, viewer_html
from src.dashboard.data import (class_counts, confusion_table, load_scores, per_class_table,
                                predictions_table, summarise)
from src.inference import build_model, fit_scaler
from src.utils import load_config, resolve

LABELS = load_config()["labels"]


def test_summary_from_saved_results():
    scores = load_scores(resolve("results") / "fusion")
    summary = summarise(scores)
    assert set(summary["model"]) == {"text", "audio", "early", "late", "gated"}
    assert summary["macro_f1_mean"].between(0, 1).all()


def test_per_class_table_averages_runs():
    def run(value):
        per_class = {l: {"f1-score": value} for l in LABELS}
        return {m: {"test": {"per_class": per_class}}
                for m in ["text", "audio", "early", "late", "gated"]}

    table = per_class_table([run(0.2), run(0.4)], LABELS)
    assert len(table) == 5 * 7 and np.allclose(table["f1"], 0.3)


def test_confusion_table_shares():
    table = confusion_table([[3, 1], [0, 0]], ["a", "b"])
    assert table["share"].tolist() == [0.75, 0.25, 0.0, 0.0]


def test_class_counts_without_data(tmp_path):
    assert class_counts(tmp_path) is None


def test_predictions_table_rows_and_columns():
    rng = np.random.default_rng(0)
    text = rng.normal(size=(5, 8)).astype(np.float32)
    audio = rng.normal(size=(5, 6)).astype(np.float32)
    bundle = {"labels": LABELS,
              "scalers": {"text": fit_scaler(text), "audio": fit_scaler(audio)},
              "models": {n: build_model(n, 8, 6, 7).eval() for n in ["text", "audio", "gated"]}}
    meta = pd.DataFrame({"id": list("abcde"), "text": ["hi"] * 5, "emotion": ["joy"] * 5})
    table = predictions_table(meta, text, audio, bundle)
    assert len(table) == 5
    assert set(table["gated_pred"]) <= set(LABELS)
    assert table["text_conf"].between(0, 1).all()


def test_every_page_runs_without_errors():
    """Opens the real app headless and visits each page."""
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_file(str(resolve("dashboard.py")), default_timeout=300).run()
    for page in ["Overview", "Try it", "3D emotion map", "Model comparison", "By emotion",
                 "Training curves", "Test predictions", "Dataset"]:
        app.sidebar.radio[0].set_value(page).run()
        assert not app.exception, f"{page}: {[e.value for e in app.exception]}"


def test_3d_projection_and_viewer():
    x = np.random.default_rng(0).normal(size=(30, 10))
    points, kept = project_3d(x)
    assert points.shape == (30, 3) and 0 < kept <= 1 and np.abs(points).max() <= 1.2
    html = viewer_html(points, ["joy"] * 30, ["</script><b>x"] * 30, {"joy": "#fff"})
    assert html.count("</script>") == 1          # transcripts cannot break out of the script
