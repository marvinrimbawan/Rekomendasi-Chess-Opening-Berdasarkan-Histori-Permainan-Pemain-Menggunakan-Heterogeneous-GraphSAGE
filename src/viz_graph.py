"""viz_graph.py - Visualisasi Langkah 4.2, 5.4, dan 5.5 (3 visual graf + elo residual + derajat).

Jalankan:  python viz_graph.py     (butuh data/games.csv; gambar -> results/figures)
"""
from pathlib import Path

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

FIG_DIR = Path("results/figures")

EDGE_COLORS = {"white": "#f59e0b", "black": "#1e293b"}
EDGE_RAD = {"white": 0.12, "black": -0.12}
ECO_COLORS = {"A": "#ef4444", "B": "#10b981", "C": "#3b82f6", "D": "#8b5cf6", "E": "#ec4899"}
PLAYER_COLOR, CENTER_COLOR = "#94a3b8", "#fbbf24"


def simpan_fig(fig, nama):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / f"{nama}.png", dpi=150, bbox_inches="tight")


def _finish(fig, nama, show):
    plt.tight_layout()
    simpan_fig(fig, nama)
    if show:
        plt.show()
    return fig


# ---------------------------------------------------------------- 4.2 & 5.4
def plot_elo_residual(train_int, res_open, min_games=30, show=True):
    fig, ax = plt.subplots(1, 3, figsize=(18, 4.4))
    ax[0].hist(train_int["residual"], bins=50, color="#64748b", edgecolor="white")
    ax[0].axvline(0, color="#ef4444", linestyle="--")
    ax[0].set_title(f"Distribusi residual Elo (Train), rata-rata = {train_int['residual'].mean():.3f}")
    ax[0].set_xlabel("Skor aktual - Expected Elo")
    for i, color in enumerate(["white", "black"]):
        top = res_open[res_open["color"] == color].nlargest(10, "mean_residual")[::-1]
        ax[i + 1].barh(top["opening_code"], top["mean_residual"],
                       color="#f59e0b" if color == "white" else "#1e293b")
        ax[i + 1].set_title(f"10 opening dengan residual tertinggi ({color}, >= {min_games} game)")
        ax[i + 1].set_xlabel("Rata-rata residual")
    for a in ax:
        a.grid(alpha=0.25)
    return _finish(fig, "elo_residual", show)


def plot_degree_distribution(deg_player, deg_opening, show=True):
    fig, ax = plt.subplots(1, 2, figsize=(13, 3.8))
    ax[0].hist(deg_player, bins=40, color="#94a3b8", edgecolor="white")
    ax[0].set_yscale("log")
    ax[0].set_title("Distribusi derajat node player")
    ax[0].set_xlabel("Jumlah edge")
    ax[1].hist(deg_opening, bins=40, color="#3b82f6", edgecolor="white")
    ax[1].set_yscale("log")
    ax[1].set_title("Distribusi derajat node opening")
    ax[1].set_xlabel("Jumlah edge")
    for a in ax:
        a.grid(alpha=0.25)
    return _finish(fig, "graf_derajat", show)


# ---------------------------------------------------------------- 5.5 helper
def _edge_width(wins, w_max):
    return 0.6 + 2.4 * np.sqrt(wins / max(w_max, 1))


def _draw_colored_edges(G, pos, edges, ax, w_max):
    for color, rad in EDGE_RAD.items():
        sub = edges[edges["color"] == color]
        if sub.empty:
            continue
        nx.draw_networkx_edges(G, pos, ax=ax, edgelist=list(zip(sub["u"], sub["v"])),
                               width=[_edge_width(w, w_max) for w in sub["wins"]],
                               edge_color=EDGE_COLORS[color], alpha=0.55, arrows=True,
                               arrowstyle="-", connectionstyle=f"arc3,rad={rad}")


def _draw_nodes(G, pos, nodes, sizes, colors, ax, edgecolor="white"):
    coll = nx.draw_networkx_nodes(G, pos, nodelist=nodes, node_size=sizes, node_color=colors,
                                  edgecolors=edgecolor, linewidths=1.2, ax=ax)
    coll.set_zorder(3)


def _legend(ax, codes, loc="lower left", **kw):
    handles = [Line2D([0], [0], color=EDGE_COLORS["white"], lw=3, label="Menang sebagai Putih"),
               Line2D([0], [0], color=EDGE_COLORS["black"], lw=3, label="Menang sebagai Hitam"),
               Line2D([0], [0], marker="o", color="w", markerfacecolor=PLAYER_COLOR, markersize=9, label="Pemain")]
    for fam in sorted({c[0] for c in codes if c and c[0] in ECO_COLORS}):
        handles.append(Patch(facecolor=ECO_COLORS[fam], label=f"Opening ECO {fam}"))
    ax.legend(handles=handles, loc=loc, fontsize=8, framealpha=0.9, **kw)


# ---------------------------------------------------------------- 5.5 visual
def plot_graph_schema(metadata, node_info=None, figsize=(10, 4.6), show=True):
    """Visual 1: skema graf heterogen (tipe node & edge)."""
    node_types, edge_types = metadata
    pos = {nt: (i * 1.0, 0.0) for i, nt in enumerate(node_types)}
    fig, ax = plt.subplots(figsize=figsize)
    for nt, (x, y) in pos.items():
        ax.scatter([x], [y], s=5500, color=CENTER_COLOR if nt == node_types[0] else "#93c5fd",
                   edgecolors="#334155", linewidths=1.5, zorder=3)
        ax.text(x, y, nt, ha="center", va="center", fontsize=12, fontweight="bold", zorder=4)
        if node_info and nt in node_info:
            ax.text(x, y - 0.17, node_info[nt], ha="center", va="top", fontsize=9, color="#475569")
    pair_count = {}
    for src, rel, dst in edge_types:
        k = pair_count.get((src, dst), 0)
        pair_count[(src, dst)] = k + 1
        rad = -(0.3 + 0.3 * k)
        (x0, y0), (x1, y1) = pos[src], pos[dst]
        color = EDGE_COLORS["black"] if "black" in rel else EDGE_COLORS["white"]
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0), zorder=2,
                    arrowprops=dict(arrowstyle="-|>", color=color, lw=2, shrinkA=32, shrinkB=32,
                                    connectionstyle=f"arc3,rad={rad}"))
        mx = (x0 + x1) / 2 + 0.5 * rad * (y1 - y0)
        my = (y0 + y1) / 2 - 0.5 * rad * (x1 - x0)
        ax.text(mx, my, rel, ha="center", va="center", fontsize=9, color=color, zorder=5,
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=color, lw=1))
    ax.set_xlim(-0.5, len(node_types) - 0.5)
    ax.set_ylim(-0.6, 0.6)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title("Skema Graf Heterogen (HeteroData)", fontsize=13, fontweight="bold")
    return _finish(fig, "graf_skema", show)


def plot_player_ego_graph(pos_df, player, max_openings=10, max_others=3, desc_map=None,
                          figsize=(11, 9), show=True):
    """Visual 2: ego-graph 2-hop satu pemain."""
    mine = pos_df[pos_df["player"] == player]
    if mine.empty:
        raise ValueError(f"Pemain '{player}' tidak ada di data Train.")
    top_open = mine.groupby("opening_code")["wins"].sum().nlargest(max_openings).index
    mine = mine[mine["opening_code"].isin(top_open)]
    others = pos_df[pos_df["opening_code"].isin(top_open) & (pos_df["player"] != player)]
    tot = others.groupby(["opening_code", "player"], as_index=False)["wins"].sum()
    keep = tot.sort_values("wins", ascending=False).groupby("opening_code").head(max_others)[["opening_code", "player"]]
    others = others.merge(keep, on=["opening_code", "player"])

    edges = pd.concat([mine, others], ignore_index=True)
    edges["u"] = "P:" + edges["player"].astype(str)
    edges["v"] = "O:" + edges["opening_code"].astype(str)
    G = nx.DiGraph()
    G.add_edges_from(zip(edges["u"], edges["v"]))

    center = f"P:{player}"
    open_nodes = [f"O:{c}" for c in top_open]
    other_nodes = [n for n in G.nodes if n.startswith("P:") and n != center]
    pos = nx.shell_layout(G, nlist=[s for s in ([center], open_nodes, other_nodes) if s])

    fig, ax = plt.subplots(figsize=figsize)
    _draw_colored_edges(G, pos, edges, ax, edges["wins"].max())
    _draw_nodes(G, pos, other_nodes, 160, PLAYER_COLOR, ax)
    _draw_nodes(G, pos, open_nodes, 1300, [ECO_COLORS.get(n[2], "#64748b") for n in open_nodes], ax)
    _draw_nodes(G, pos, [center], 2600, CENTER_COLOR, ax, edgecolor="#334155")
    nx.draw_networkx_labels(G, pos, ax=ax, font_size=8, font_color="white", font_weight="bold",
                            labels={n: n[2:] for n in open_nodes})
    for n in open_nodes:
        name = (desc_map or {}).get(n[2:], "")
        if name:
            ax.text(pos[n][0], pos[n][1] - 0.075, name[:22], ha="center", va="top", fontsize=7, zorder=5,
                    bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.8))
    nx.draw_networkx_labels(G, pos, ax=ax, font_size=10, font_weight="bold", labels={center: str(player)})
    _legend(ax, [n[2:] for n in open_nodes])
    ax.set_title(f"Ego-graph 2-hop pemain '{player}'\n(tebal garis = jumlah kemenangan; "
                 f"{len(open_nodes)} opening, {len(other_nodes)} pemain lain)", fontsize=12)
    ax.axis("off")
    return _finish(fig, "graf_ego", show)


def plot_bipartite_subgraph(pos_df, n_players=25, n_openings=18, desc_map=None, figsize=(11, 10), show=True):
    """Visual 3: subgraf bipartit pemain teratas x opening terpopuler."""
    top_open = pos_df.groupby("opening_code")["wins"].sum().nlargest(n_openings).index
    sub = pos_df[pos_df["opening_code"].isin(top_open)]
    top_players = sub.groupby("player")["wins"].sum().nlargest(n_players).index
    sub = sub[sub["player"].isin(top_players)].copy()

    openings = sorted(sub["opening_code"].unique())
    o_rank = {o: i for i, o in enumerate(openings)}
    sub["o_rank"] = sub["opening_code"].map(o_rank)
    bary = {p: np.average(g["o_rank"], weights=g["wins"]) for p, g in sub.groupby("player")}
    players = sorted(bary, key=bary.get)

    pos = {f"P:{p}": (0.0, -i / max(len(players) - 1, 1)) for i, p in enumerate(players)}
    pos.update({f"O:{o}": (1.0, -i / max(len(openings) - 1, 1)) for i, o in enumerate(openings)})
    sub["u"] = "P:" + sub["player"].astype(str)
    sub["v"] = "O:" + sub["opening_code"].astype(str)
    G = nx.DiGraph()
    G.add_edges_from(zip(sub["u"], sub["v"]))

    fig, ax = plt.subplots(figsize=figsize)
    _draw_colored_edges(G, pos, sub, ax, sub["wins"].max())
    o_wins = sub.groupby("opening_code")["wins"].sum()
    _draw_nodes(G, pos, [f"P:{p}" for p in players], 130, PLAYER_COLOR, ax)
    _draw_nodes(G, pos, [f"O:{o}" for o in openings], [120 + 700 * o_wins[o] / o_wins.max() for o in openings],
                [ECO_COLORS.get(o[0], "#64748b") for o in openings], ax)
    for p in players:
        x, y = pos[f"P:{p}"]
        ax.text(x - 0.03, y, str(p), ha="right", va="center", fontsize=8)
    for o in openings:
        x, y = pos[f"O:{o}"]
        ax.text(x + 0.04, y, f"{o}  {(desc_map or {}).get(o, '')[:28]}", ha="left", va="center", fontsize=8)
    _legend(ax, openings, loc="upper center", bbox_to_anchor=(0.5, -0.01), ncol=4)
    ax.set_xlim(-0.55, 1.65)
    ax.set_title(f"Subgraf bipartit: {len(players)} pemain teratas x {len(openings)} opening terpopuler (Train)",
                 fontsize=12)
    ax.axis("off")
    return _finish(fig, "graf_bipartit", show)


def run_viz(show: bool = True):
    from graph_builder import build_graph, elo_residual_by_opening, graph_statistics
    from preprocessing import chronological_split, load_and_clean

    g = build_graph(*chronological_split(load_and_clean()))
    plot_elo_residual(g.train_int, elo_residual_by_opening(g.train_int), show=show)
    _, deg_p, deg_o = graph_statistics(g)
    plot_degree_distribution(deg_p, deg_o, show=show)
    d = g.data
    plot_graph_schema(d.metadata(), {nt: f"{d[nt].num_nodes:,} node | {d[nt].x.size(1)} fitur"
                                     for nt in d.node_types}, show=show)
    contoh = g.train_pos.groupby("player")["wins"].sum().idxmax()  # ganti username bila perlu
    plot_player_ego_graph(g.train_pos, contoh, desc_map=g.opening_desc_map, show=show)
    plot_bipartite_subgraph(g.train_pos, desc_map=g.opening_desc_map, show=show)
    return g


if __name__ == "__main__":
    run_viz()

