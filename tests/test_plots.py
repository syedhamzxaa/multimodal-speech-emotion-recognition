import json

import numpy as np

from src.visualization.plots import (MODEL_ORDER, load_fusion_runs, plot_confusion,
                                     plot_fraction_curves, plot_gate_by_class,
                                     plot_model_comparison, plot_training_curves)

LABELS = ["a", "b", "c"]


def fake_result(fraction, seed):
    res = {"settings": {"audio": "wavlm", "fraction": fraction, "seed": seed}}
    for i, m in enumerate(MODEL_ORDER):
        res[m] = {"test": {"accuracy": 0.5, "macro_f1": 0.3 + 0.02 * i + fraction * 0.1,
                           "weighted_f1": 0.5}}
    return res


def test_loading_and_all_plots(tmp_path):
    for frac in (0.5, 1.0):
        for seed in (1, 2):
            (tmp_path / f"wavlm_f{frac}_s{seed}.json").write_text(json.dumps(fake_result(frac, seed)))
    df = load_fusion_runs(tmp_path, "wavlm")
    assert len(df) == 2 * 2 * len(MODEL_ORDER)

    plot_model_comparison(df, tmp_path / "cmp.png")
    plot_fraction_curves(df, tmp_path / "frac.png")
    plot_confusion(np.array([[5, 1, 0], [2, 3, 0], [0, 0, 0]]), LABELS, "cm", tmp_path / "cm.png")
    hist = [{"epoch": e, "train_loss": 2 - e * 0.1, "dev_loss": 2 - e * 0.05, "dev_macro_f1": 0.1 * e}
            for e in range(1, 5)]
    plot_training_curves(hist, "curves", tmp_path / "curves.png")
    plot_gate_by_class([{"a": 0.6, "b": 0.7}, {"a": 0.5, "b": 0.8}], tmp_path / "gate.png")

    for name in ["cmp", "frac", "cm", "curves", "gate"]:
        assert (tmp_path / f"{name}.png").stat().st_size > 1000
