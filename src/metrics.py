"""Metrik ranking: HitRate@K, Recall@K, NDCG@10, AUC (per pemain per warna, lalu dirata-rata)."""
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.graph_builder import RELATIONS  # noqa: E402

METRIC_COLS = ["HitRate@5", "HitRate@10", "Recall@5", "Recall@10", "NDCG@10", "AUC"]


def build_pos_sets(edge_dict):
    """{warna: {idx_pemain: set(idx_opening)}} dari dict edge."""
    out = {"white": {}, "black": {}}
    for color, rel in RELATIONS:
        ei = edge_dict[("player", rel, "opening")].numpy()
        for p, o in zip(ei[0], ei[1]):
            out[color].setdefault(int(p), set()).add(int(o))
    return out


def evaluate_ranking(score_fn, gt_dict, train_pos_sets, num_openings, mask_train=False, ks=(5, 10)):
    """score_fn(players, color) -> array [n_players, num_openings].

    mask_train=True -> skenario Novel: opening yang sudah dimenangkan di Train dikeluarkan
    dari ranking dan ground truth.
    """
    metrics = {m: [] for m in METRIC_COLS}
    for color in ["white", "black"]:
        player_gt = gt_dict[color]
        if not player_gt:
            continue
        players = sorted(player_gt)
        scores_mat = score_fn(players, color)
        for row, p in enumerate(players):
            seen = train_pos_sets[color].get(p, set()) if mask_train else set()
            true_items = player_gt[p] - seen
            if not true_items:
                continue
            scores = scores_mat[row].astype(np.float64).copy()
            if seen:
                scores[list(seen)] = -1e9
            ranked = np.argsort(-scores)

            for k in ks:
                hits = len(set(ranked[:k].tolist()) & true_items)
                metrics[f"HitRate@{k}"].append(float(hits > 0))
                metrics[f"Recall@{k}"].append(hits / len(true_items))

            dcg = sum(1.0 / np.log2(r + 2) for r, item in enumerate(ranked[:10]) if item in true_items)
            idcg = sum(1.0 / np.log2(r + 2) for r in range(min(len(true_items), 10)))
            metrics["NDCG@10"].append(dcg / idcg)

            valid = np.ones(num_openings, dtype=bool)
            if seen:
                valid[list(seen)] = False
            y_true = np.zeros(num_openings, dtype=int)
            y_true[list(true_items)] = 1
            if 0 < y_true[valid].sum() < valid.sum():
                metrics["AUC"].append(roc_auc_score(y_true[valid], scores[valid]))
    return {m: float(np.mean(v)) if v else float("nan") for m, v in metrics.items()}
