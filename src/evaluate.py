"""Tahap 6 -- evaluasi Test: Full Repertoire & Novel Opening Discovery vs Random & Popularity.

Jalankan:  python src/evaluate.py      (butuh keluaran train.py)
Keluaran : results/metrics_full.csv, results/metrics_novel.csv, results/figures/evaluasi_test.png
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import BEST_MODEL_PT, RESULT_DIR, SEED, ensure_dirs, get_device, save_fig, show  # noqa: E402
from src.baselines import make_popularity_scorer, make_random_scorer  # noqa: E402
from src.graph_builder import load_graph  # noqa: E402
from src.metrics import METRIC_COLS, build_pos_sets, evaluate_ranking  # noqa: E402
from src.model import build_model  # noqa: E402
from src.preprocessing import load_splits  # noqa: E402
from src.train import make_scorer  # noqa: E402


def load_state(device=None):
    """Muat semua keluaran tahap sebelumnya + model terbaik. Dipakai evaluate.py dan recommend.py."""
    device = device or get_device()
    splits = load_splits()
    bundle, mappings = load_graph()
    data = bundle["data"]
    model = build_model(data, mappings["num_openings"], device)
    model.load_state_dict(torch.load(BEST_MODEL_PT, map_location=device))
    model.eval()
    x_dict = {k: v.to(device) for k, v in data.x_dict.items()}
    full_mp = {k: v.to(device) for k, v in data.edge_index_dict.items()}
    with torch.no_grad():
        z_final = model.encode(x_dict, full_mp)
    return {
        "splits": splits, "bundle": bundle, "mappings": mappings, "model": model, "device": device,
        "graphsage_scorer": make_scorer(model, z_final, device),
        "train_pos_sets": build_pos_sets(bundle["train_edges"]),
        "val_gt": build_pos_sets(bundle["val_edges"]),
        "test_gt": build_pos_sets(bundle["test_edges"]),
    }


def run_evaluation(state, save=True):
    m = state["mappings"]
    scorers = {
        "Random": make_random_scorer(m["num_openings"], SEED),
        "Popularity (Train)": make_popularity_scorer(state["splits"]["train_pos"], m["opening2idx"], m["num_openings"]),
        "Hetero GraphSAGE": state["graphsage_scorer"],
    }
    args = (state["test_gt"], state["train_pos_sets"], m["num_openings"])
    res_full = pd.DataFrame({n: evaluate_ranking(f, *args, mask_train=False) for n, f in scorers.items()}).T[METRIC_COLS]
    res_novel = pd.DataFrame({n: evaluate_ranking(f, *args, mask_train=True) for n, f in scorers.items()}).T[METRIC_COLS]
    if save:
        ensure_dirs()
        res_full.round(4).to_csv(RESULT_DIR / "metrics_full.csv")
        res_novel.round(4).to_csv(RESULT_DIR / "metrics_novel.csv")
    return res_full, res_novel


def plot_evaluation(res_full, res_novel, do_show=True):
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.4))
    plot_cols = ["HitRate@10", "Recall@10", "NDCG@10", "AUC"]
    for ax, (judul, res) in zip(axes, [("Full Repertoire Ranking", res_full), ("Novel Opening Discovery", res_novel)]):
        res[plot_cols].T.plot(kind="bar", ax=ax, color=["#94a3b8", "#f59e0b", "#2563eb"], width=0.75)
        ax.set_title(f"Test: {judul}")
        ax.set_ylabel("Skor")
        ax.set_ylim(0, 1.05)
        ax.tick_params(axis="x", rotation=0)
        ax.grid(axis="y", alpha=0.25)
        ax.legend(fontsize=8)
    plt.tight_layout()
    save_fig(fig, "evaluasi_test")
    show(fig) if do_show else plt.close(fig)


def gain_summary(res_full, res_novel):
    """Perubahan relatif GraphSAGE terhadap baseline terbaik (untuk bahan laporan)."""
    lines = []
    for judul, res in [("Full", res_full), ("Novel", res_novel)]:
        base = res.loc[["Random", "Popularity (Train)"]].max()
        gain = (res.loc["Hetero GraphSAGE"] - base) / base.replace(0, np.nan) * 100
        lines.append(f"{judul:5s} | perubahan GraphSAGE vs baseline terbaik (%): "
                     + ", ".join(f"{m} {g:+.1f}" for m, g in gain.items()))
    return "\n".join(lines)


if __name__ == "__main__":
    import matplotlib
    matplotlib.use("Agg")
    st = load_state()
    n = st["mappings"]["num_openings"]
    print(f"Pemain dievaluasi -> Val: white {len(st['val_gt']['white']):,}, black {len(st['val_gt']['black']):,} | "
          f"Test: white {len(st['test_gt']['white']):,}, black {len(st['test_gt']['black']):,}")
    full, novel = run_evaluation(st)
    print("=== TEST: FULL REPERTOIRE RANKING ===");   print(full.round(4).to_string())
    print("=== TEST: NOVEL OPENING DISCOVERY ===");   print(novel.round(4).to_string())
    plot_evaluation(full, novel, do_show=False)
    print(gain_summary(full, novel))
