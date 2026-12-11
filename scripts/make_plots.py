"""Make all figures from the saved results.

    python -m scripts.make_plots            # WavLM-based fusion results
    python -m scripts.make_plots --audio cnn

Figures go to results/figures/. Only existing result files are used.
"""
import argparse
import json

from src.utils import load_config, resolve
from src.visualization.plots import (MODEL_ORDER, load_fusion_runs, plot_confusion,
                                     plot_fraction_curves, plot_gate_by_class,
                                     plot_model_comparison, plot_training_curves)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--audio", choices=["wavlm", "cnn"], default="wavlm")
    args = parser.parse_args()

    cfg = load_config()
    labels = cfg["labels"]
    results = resolve(cfg["paths"]["results_dir"])
    fig_dir = results / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    tag = args.audio

    df = load_fusion_runs(results / "fusion", args.audio)
    if df.empty:
        raise SystemExit("no fusion results found - run scripts/run_experiments.py first")
    plot_model_comparison(df, fig_dir / f"{tag}_model_comparison.png")
    plot_fraction_curves(df, fig_dir / f"{tag}_fraction_curves.png")

    # confusion matrices + training curves + gate, from the full-data seed-42 run
    run = json.loads((results / "fusion" / f"{args.audio}_f1.0_s42.json").read_text())
    for model in MODEL_ORDER:
        plot_confusion(run[model]["test"]["confusion_matrix"], labels,
                       f"{model} (test, seed 42)", fig_dir / f"{tag}_confusion_{model}.png")
    for model in ["text", "audio", "early", "gated"]:
        plot_training_curves(run[model]["history"], f"{model} training (seed 42)",
                             fig_dir / f"{tag}_curves_{model}.png")
    gates = [json.loads(p.read_text())["gated"]["text_gate_by_true_class"]
             for p in sorted((results / "fusion").glob(f"{args.audio}_f1.0_s*.json"))]
    plot_gate_by_class(gates, fig_dir / f"{tag}_gate_by_class.png")
    print("saved figures to", fig_dir)


if __name__ == "__main__":
    main()
