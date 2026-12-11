"""Tahap 7 -- rekomendasi Top-K opening per pemain per warna + visualisasi proses rekomendasi.

Jalankan:  python src/recommend.py     (butuh keluaran train.py)
Keluaran : results/figures/rekomendasi_<pemain>_<warna>.png
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import CFG, save_fig, show  # noqa: E402
from src.viz_graph import ECO_COLORS, EDGE_COLORS  # noqa: E402


def make_recommender(state):
    """Kumpulkan semua yang dibutuhkan recommend_openings dari hasil evaluate.load_state()."""
    m = state["mappings"]
    return {
        "scorer": state["graphsage_scorer"],
        "player2idx": m["player2idx"], "idx2opening": m["idx2opening"],
        "opening_desc_map": m["opening_desc_map"], "train_players": m["train_players"],
        "train_pos_sets": state["train_pos_sets"], "test_gt": state["test_gt"],
        "train_pos": state["splits"]["train_pos"],
    }


def recommend_openings(rc, player_user, color="white", top_k=CFG["top_k"], exclude_train=False):
    """Top-K opening untuk satu pemain. exclude_train=True -> hanya opening yang belum pernah dimenangkan."""
    if player_user not in rc["player2idx"]:
        raise ValueError(f"Pemain '{player_user}' tidak ada di data Train (cold-start).")
    p_idx = rc["player2idx"][player_user]
    scores = rc["scorer"]([p_idx], color)[0].astype(np.float64)
    train_seen = rc["train_pos_sets"][color].get(p_idx, set())
    test_wins = rc["test_gt"][color].get(p_idx, set())
    if exclude_train and train_seen:
        scores[list(train_seen)] = -1e9
    rows = []
    for rank, o_idx in enumerate(np.argsort(-scores)[:top_k], start=1):
        code_ = rc["idx2opening"][int(o_idx)]
        rows.append({
            "Rank": rank,
            "ECO": code_,
            "Opening": rc["opening_desc_map"].get(code_, "-"),
            "Score": round(float(scores[o_idx]), 3),
            "Menang_di_Train": "Ya" if int(o_idx) in train_seen else "Baru",
            "Menang_di_Test": "Ya" if int(o_idx) in test_wins else "-",
        })
    return pd.DataFrame(rows)


def pick_sample_players(rc, n=2):
    """Pemain contoh: ada di Train dan punya kemenangan putih & hitam di Test (paling banyak kemenangan)."""
    both = sorted(set(rc["test_gt"]["white"]) & set(rc["test_gt"]["black"]),
                  key=lambda p: len(rc["test_gt"]["white"][p]) + len(rc["test_gt"]["black"][p]), reverse=True)
    priority = ["MagnusCarlsen", "Hikaru", "FabianoCaruana", "AnishGiri", "LevonAronian", "nihalsarin"]
    out = [p for p in priority if p in rc["player2idx"] and rc["player2idx"][p] in both]
    for p_idx in both:
        if len(out) >= n:
            break
        if rc["train_players"][p_idx] not in out:
            out.append(rc["train_players"][p_idx])
    return out[:n]


_REC, _HIT, _GRAY, _GOLD = "#7c3aed", "#16a34a", "#94a3b8", "#fbbf24"
_RAD = {"white": 0.10, "black": -0.10}


def _arrow(ax, p0, p1, color, lw=1.5, ls="-", rad=0.0, alpha=0.8, sA=10, sB=12):
    ax.annotate("", xy=p1, xytext=p0, zorder=2,
                arrowprops=dict(arrowstyle="-|>", color=color, lw=lw, linestyle=ls, alpha=alpha,
                                shrinkA=sA, shrinkB=sB, mutation_scale=11, connectionstyle=f"arc3,rad={rad}"))


def _spread(n, center, span):
    return [center] if n == 1 else list(np.linspace(center + span / 2, center - span / 2, n))


def plot_recommendation_graph(rc, player_user, color="white", top_k=5, exclude_train=False,
                              max_known=8, n_context=3, figsize=(15, 9)):
    rec = recommend_openings(rc, player_user, color=color, top_k=top_k, exclude_train=exclude_train)
    train_pos, opening_desc_map = rc["train_pos"], rc["opening_desc_map"]
    codes = rec["ECO"].tolist()
    n_rec = len(codes)

    mine = train_pos[train_pos["player"] == player_user]
    known = mine.groupby("opening_code")["wins"].sum().nlargest(max_known).index.tolist()
    mine = mine[mine["opening_code"].isin(known)]
    ctx = train_pos[(train_pos["color"] == color) & train_pos["opening_code"].isin(codes)
                    & (train_pos["player"] != player_user)]
    ctx = ctx.sort_values("wins", ascending=False).groupby("opening_code").head(n_context)

    X = {"known": 0.0, "player": 1.9, "rec": 3.9, "ctx": 5.9}
    STEP = 1.5
    y_rec = {c: -STEP * i for i, c in enumerate(codes)}
    y_bot = -STEP * (n_rec - 1)
    y_mid = y_bot / 2
    y_known = dict(zip(known, _spread(len(known), y_mid, max(-y_bot, 3.0))))
    ctx_players = (ctx.assign(_y=ctx["opening_code"].map(y_rec)).groupby("player")["_y"].mean()
                   .sort_values(ascending=False).index.tolist())
    y_ctx = dict(zip(ctx_players, _spread(len(ctx_players), y_mid, max(-y_bot, 2.0))))
    P = (X["player"], y_mid)

    fig, ax = plt.subplots(figsize=figsize)
    all_w = pd.concat([mine["wins"], ctx["wins"]])
    w_max = max(all_w.max() if len(all_w) else 1, 1)
    wid = lambda w: 0.8 + 2.2 * np.sqrt(w / w_max)

    for _, r in mine.iterrows():
        _arrow(ax, (X["known"], y_known[r["opening_code"]]), P, EDGE_COLORS[r["color"]],
               lw=wid(r["wins"]), rad=_RAD[r["color"]], sA=9, sB=36)
    s = rec["Score"].astype(float)
    s_w = 1.8 + 2.7 * (s - s.min()) / (s.max() - s.min()) if s.max() > s.min() else pd.Series(3.0, index=s.index)
    for (_, r), lw in zip(rec.iterrows(), s_w):
        _arrow(ax, P, (X["rec"], y_rec[r["ECO"]]), _REC, lw=lw, ls=(0, (5, 3)), alpha=0.95, sA=36, sB=24)
    for _, r in ctx.iterrows():
        _arrow(ax, (X["ctx"], y_ctx[r["player"]]), (X["rec"], y_rec[r["opening_code"]]),
               EDGE_COLORS[color], lw=wid(r["wins"]), alpha=0.5, sA=7, sB=24)

    for c, y in y_known.items():
        ax.scatter([X["known"]], [y], s=380, color=ECO_COLORS.get(c[0], "#64748b"), edgecolors="white", zorder=3)
        ax.text(X["known"] - 0.15, y, f"{c}  {opening_desc_map.get(c, '')[:22]}", ha="right", va="center", fontsize=8)
    if not known:
        ax.text(X["known"], y_mid, "Tidak ada edge menang\ndi Train", ha="center", va="center",
                fontsize=9, color="#64748b", style="italic")

    ax.scatter([P[0]], [P[1]], s=3200, color=_GOLD, edgecolors="#334155", linewidths=2, zorder=3)
    ax.text(P[0], P[1] - 0.5, str(player_user), ha="center", va="top", fontsize=10, fontweight="bold", zorder=5,
            bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.85))

    for _, r in rec.iterrows():
        c, y = r["ECO"], y_rec[r["ECO"]]
        hit = r["Menang_di_Test"] == "Ya"
        ax.scatter([X["rec"]], [y], s=1200, color=ECO_COLORS.get(c[0], "#64748b"), zorder=3,
                   edgecolors=_HIT if hit else _GRAY, linewidths=3.5 if hit else 1.5)
        ax.text(X["rec"], y, f"#{int(r['Rank'])}", ha="center", va="center", color="white",
                fontsize=10, fontweight="bold", zorder=4)
        status = ("Baru" if r["Menang_di_Train"] == "Baru" else "Ada di Train") + \
                 (" | hit di Test" if hit else " | tidak di Test")
        ax.text(X["rec"], y - 0.42, f"{c} | skor {float(r['Score']):.2f}\n{str(r['Opening'])[:26]}\n{status}",
                ha="center", va="top", fontsize=7.5, zorder=5, linespacing=1.15, color=_HIT if hit else "black",
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.85))

    for p, y in y_ctx.items():
        ax.scatter([X["ctx"]], [y], s=130, color=_GRAY, edgecolors="white", zorder=3)
        ax.text(X["ctx"] + 0.15, y, str(p), ha="left", va="center", fontsize=7.5)

    top_y = 0.8
    for key, txt in [("known", "Opening yang pernah\ndimenangkan (Train)"), ("player", "Pemain"),
                     ("rec", f"Top-{n_rec} rekomendasi\n(skor dot-product)"),
                     ("ctx", "Pemain lain yang menang\ndengan opening tsb (Train)")]:
        ax.text(X[key], top_y, txt, ha="center", va="bottom", fontsize=9.5, fontweight="bold", color="#475569")

    handles = [
        Line2D([0], [0], color=EDGE_COLORS["white"], lw=3, label="Menang sebagai Putih (Train)"),
        Line2D([0], [0], color=EDGE_COLORS["black"], lw=3, label="Menang sebagai Hitam (Train)"),
        Line2D([0], [0], color=_REC, lw=3, linestyle=(0, (5, 3)), label="Skor rekomendasi"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="white", markeredgecolor=_HIT,
               markeredgewidth=3, markersize=11, label="Hit: dimenangkan di Test"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="white", markeredgecolor=_GRAY,
               markeredgewidth=1.5, markersize=11, label="Tidak dimenangkan di Test"),
    ] + [Patch(facecolor=ECO_COLORS[f], label=f"Opening ECO {f}")
         for f in sorted({c[0] for c in codes + known if c and c[0] in ECO_COLORS})]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=4, fontsize=8, framealpha=0.9)
    ax.set_xlim(-3.3, 7.6)
    ax.set_ylim(y_bot - 1.3, top_y + 0.9)
    ax.axis("off")
    ax.set_title(f"Proses rekomendasi Top-{n_rec} opening untuk '{player_user}' "
                 f"(pegang {'PUTIH' if color == 'white' else 'HITAM'})", fontsize=13, fontweight="bold")
    plt.tight_layout()
    save_fig(fig, f"rekomendasi_{player_user}_{color}")
    show(fig)
    return rec


if __name__ == "__main__":
    import matplotlib
    matplotlib.use("Agg")
    from src.evaluate import load_state
    rc = make_recommender(load_state())
    sampel = pick_sample_players(rc)
    for nama in sampel:
        for warna, label in [("white", "PUTIH"), ("black", "HITAM")]:
            print(f"\n>>> Top-5 rekomendasi untuk '{nama}' (pegang {label})")
            print(recommend_openings(rc, nama, color=warna).to_string(index=False))
    for warna in ("white", "black"):
        plot_recommendation_graph(rc, sampel[0], color=warna)
