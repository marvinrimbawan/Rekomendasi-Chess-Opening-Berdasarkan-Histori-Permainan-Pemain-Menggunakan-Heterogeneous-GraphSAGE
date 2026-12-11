"""graph_builder.py - Langkah 4 (interaksi pemain-opening) & Langkah 5 (graf heterogen + fitur node).

Semua mapping ID, fitur, dan scaler HANYA dihitung dari data Train (tanpa kebocoran).

Pemakaian:
    from preprocessing import load_and_clean, chronological_split
    from graph_builder import build_graph
    train_df, val_df, test_df = chronological_split(load_and_clean())
    g = build_graph(train_df, val_df, test_df)
    g.data            # HeteroData (graf Train, dengan reverse edge)
    g.val_edges       # ground truth Validation  {(src, rel, dst): edge_index}
    g.train_pos       # DataFrame edge positif Train (player, color, opening_code, wins, ...)
"""
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
from torch_geometric.data import HeteroData

MIN_WINS_POSITIVE = 1   # interaksi positif: menang >= 1 kali
ECO_FAMILIES = ["A", "B", "C", "D", "E"]
PLAYER_FEATS = ["last_rating", "avg_rating", "win_rate", "draw_rate", "log_games", "white_share"]
OPENING_FEATS = [f"eco_{f}" for f in ECO_FAMILIES] + ["avg_player_rating", "white_win_rate",
                                                      "black_win_rate", "log_games"]
RELATIONS = [("white", "plays_white"), ("black", "plays_black")]


# ----------------------------------------------------------------------------
# Langkah 4 - interaksi
# ----------------------------------------------------------------------------
def expand_interactions(sub_df: pd.DataFrame) -> pd.DataFrame:
    """Satu game -> dua interaksi (putih & hitam), lengkap dengan Elo expected & residual."""
    frames = []
    for color, me, opp in [("white", "white", "black"), ("black", "black", "white")]:
        frames.append(pd.DataFrame({
            "end_time": sub_df["end_time"].to_numpy(),
            "player": sub_df[f"{me}_user"].astype(str).to_numpy(),
            "color": color,
            "opening_code": sub_df["opening_code"].astype(str).to_numpy(),
            "rating": sub_df[f"{me}_rating"].to_numpy(dtype=np.float32),
            "opp_rating": sub_df[f"{opp}_rating"].to_numpy(dtype=np.float32),
            "score": np.where(sub_df["winner"] == me, 1.0,
                              np.where(sub_df["winner"] == "draw", 0.5, 0.0)),
            "win": (sub_df["winner"] == me).to_numpy().astype(np.int64),
        }))
    out = pd.concat(frames, ignore_index=True)
    out["expected_elo"] = 1.0 / (1.0 + 10.0 ** ((out["opp_rating"] - out["rating"]) / 400.0))
    out["residual"] = out["score"] - out["expected_elo"]
    return out


def elo_residual_by_opening(train_int: pd.DataFrame, min_games: int = 30) -> pd.DataFrame:
    """4.2 Analisis deskriptif residual Elo per (opening, warna) - hanya Train."""
    res = (train_int.groupby(["opening_code", "color"])
           .agg(games=("residual", "size"), mean_residual=("residual", "mean"), win_rate=("win", "mean"))
           .reset_index())
    return res[res["games"] >= min_games]


def aggregate_positive(inter_df: pd.DataFrame, min_wins: int = MIN_WINS_POSITIVE) -> pd.DataFrame:
    """4.3 Agregasi per (pemain, warna, opening); positif bila menang >= min_wins."""
    agg = inter_df.groupby(["player", "color", "opening_code"], as_index=False).agg(
        games=("score", "count"),
        wins=("win", "sum"),
        avg_score=("score", "mean"),
        avg_residual=("residual", "mean"),
    )
    return agg[agg["wins"] >= min_wins].reset_index(drop=True)


def positive_summary(train_pos, val_pos, test_pos) -> pd.DataFrame:
    xs = (train_pos, val_pos, test_pos)
    return pd.DataFrame({
        "total edge positif": [len(x) for x in xs],
        "white": [(x["color"] == "white").sum() for x in xs],
        "black": [(x["color"] == "black").sum() for x in xs],
        "pemain": [x["player"].nunique() for x in xs],
    }, index=["Train", "Validation", "Test"])


# ----------------------------------------------------------------------------
# Langkah 5 - graf
# ----------------------------------------------------------------------------
def with_reverse_edges(edge_dict: dict) -> dict:
    full = dict(edge_dict)
    full[("opening", "rev_plays_white", "player")] = edge_dict[("player", "plays_white", "opening")].flip(0)
    full[("opening", "rev_plays_black", "player")] = edge_dict[("player", "plays_black", "opening")].flip(0)
    return full


def df_to_edge_tensors(pos_df: pd.DataFrame, player2idx: dict, opening2idx: dict) -> dict:
    """Hanya pemain/opening yang ada di Train yang dipakai (cold-start dibuang)."""
    sub = pos_df[pos_df["player"].isin(player2idx) & pos_df["opening_code"].isin(opening2idx)]
    edges = {}
    for color, rel in RELATIONS:
        c_sub = sub[sub["color"] == color]
        edges[("player", rel, "opening")] = torch.tensor(
            np.vstack([c_sub["player"].map(player2idx).to_numpy(),
                       c_sub["opening_code"].map(opening2idx).to_numpy()]),
            dtype=torch.long)
    return edges


def player_features(train_int, train_players):
    """5.2 Fitur player (6) -> (tensor, scaler, DataFrame statistik mentah)."""
    p_stats = (
        train_int.sort_values("end_time", kind="stable")
        .groupby("player")
        .agg(
            last_rating=("rating", "last"),
            avg_rating=("rating", "mean"),
            win_rate=("win", "mean"),
            draw_rate=("score", lambda s: np.mean(s == 0.5)),
            games=("score", "count"),
            white_share=("color", lambda s: np.mean(s == "white")),
        )
        .reindex(train_players)
    )
    p_stats["log_games"] = np.log1p(p_stats["games"])
    scaler = StandardScaler()
    x = torch.tensor(scaler.fit_transform(p_stats[PLAYER_FEATS].values), dtype=torch.float32)
    return x, scaler, p_stats


def opening_features(train_int, train_openings):
    """5.2 Fitur opening (9): one-hot ECO A-E + 4 numerik ter-scale."""
    o_base = train_int.groupby("opening_code").agg(avg_player_rating=("rating", "mean"),
                                                   games=("score", "count")).reindex(train_openings)
    o_white_wr = (train_int[train_int["color"] == "white"].groupby("opening_code")["win"].mean()
                  .reindex(train_openings).fillna(0.5))
    o_black_wr = (train_int[train_int["color"] == "black"].groupby("opening_code")["win"].mean()
                  .reindex(train_openings).fillna(0.5))

    eco_onehot = np.zeros((len(train_openings), len(ECO_FAMILIES)), dtype=np.float32)
    for i, code_ in enumerate(train_openings):
        if code_ and code_[0] in ECO_FAMILIES:
            eco_onehot[i, ECO_FAMILIES.index(code_[0])] = 1.0

    o_num = np.column_stack([o_base["avg_player_rating"].values, o_white_wr.values,
                             o_black_wr.values, np.log1p(o_base["games"].values)])
    scaler = StandardScaler()
    x = torch.tensor(np.hstack([eco_onehot, scaler.fit_transform(o_num)]), dtype=torch.float32)
    return x, scaler


@dataclass
class GraphBundle:
    data: HeteroData
    train_edges: dict
    val_edges: dict
    test_edges: dict
    train_int: pd.DataFrame
    val_int: pd.DataFrame
    test_int: pd.DataFrame
    train_pos: pd.DataFrame
    val_pos: pd.DataFrame
    test_pos: pd.DataFrame
    player2idx: dict
    opening2idx: dict
    idx2opening: dict
    opening_desc_map: dict
    p_stats: pd.DataFrame
    player_scaler: StandardScaler = field(repr=False)
    opening_scaler: StandardScaler = field(repr=False)

    @property
    def num_players(self):
        return len(self.player2idx)

    @property
    def num_openings(self):
        return len(self.opening2idx)


def build_graph(train_df, val_df, test_df, min_wins: int = MIN_WINS_POSITIVE) -> GraphBundle:
    train_int = expand_interactions(train_df)
    val_int = expand_interactions(val_df)
    test_int = expand_interactions(test_df)

    train_pos = aggregate_positive(train_int, min_wins)
    val_pos = aggregate_positive(val_int, min_wins)
    test_pos = aggregate_positive(test_int, min_wins)

    # 5.1 mapping ID (hanya Train)
    train_players = sorted(train_int["player"].unique())
    train_openings = sorted(train_int["opening_code"].unique())
    player2idx = {p: i for i, p in enumerate(train_players)}
    opening2idx = {o: i for i, o in enumerate(train_openings)}
    idx2opening = {i: o for o, i in opening2idx.items()}
    opening_desc_map = (
        train_df.dropna(subset=["opening_name"]).groupby("opening_code")["opening_name"]
        .agg(lambda s: str(s.value_counts().index[0]).split("...")[0][:55]).to_dict()
    )

    # 5.2 fitur
    x_player, player_scaler, p_stats = player_features(train_int, train_players)
    x_opening, opening_scaler = opening_features(train_int, train_openings)

    # 5.3 edge + HeteroData
    train_edges = df_to_edge_tensors(train_pos, player2idx, opening2idx)
    val_edges = df_to_edge_tensors(val_pos, player2idx, opening2idx)
    test_edges = df_to_edge_tensors(test_pos, player2idx, opening2idx)

    data = HeteroData()
    data["player"].x = x_player
    data["opening"].x = x_opening
    for k, v in with_reverse_edges(train_edges).items():
        data[k].edge_index = v

    return GraphBundle(data, train_edges, val_edges, test_edges, train_int, val_int, test_int,
                       train_pos, val_pos, test_pos, player2idx, opening2idx, idx2opening,
                       opening_desc_map, p_stats, player_scaler, opening_scaler)


def graph_statistics(g: GraphBundle):
    """5.4 Statistik graf (sparsity, derajat, cold-start). Return (Series, deg_player, deg_opening)."""
    ew = g.train_edges[("player", "plays_white", "opening")]
    eb = g.train_edges[("player", "plays_black", "opening")]
    pairs = torch.cat([ew, eb], dim=1)
    unique_pairs = torch.unique(pairs, dim=1).size(1)
    density = unique_pairs / (g.num_players * g.num_openings)
    deg_player = torch.bincount(pairs[0], minlength=g.num_players).numpy()
    deg_opening = torch.bincount(pairs[1], minlength=g.num_openings).numpy()

    def n_cold(pos_df):
        players = set(pos_df["player"])
        return len(players - set(g.player2idx)), len(players)

    cold_val, tot_val = n_cold(g.val_pos)
    cold_test, tot_test = n_cold(g.test_pos)
    stats = pd.Series({
        "Node player": g.num_players,
        "Node opening": g.num_openings,
        "Edge plays_white": ew.size(1),
        "Edge plays_black": eb.size(1),
        "Total edge (dengan reverse)": 2 * (ew.size(1) + eb.size(1)),
        "Pasangan pemain-opening unik": unique_pairs,
        "Density (%)": round(density * 100, 4),
        "Sparsity (%)": round((1 - density) * 100, 4),
        "Rata-rata derajat player": round(deg_player.mean(), 2),
        "Rata-rata derajat opening": round(deg_opening.mean(), 2),
        "Pemain Val tidak ada di Train (cold-start)": f"{cold_val:,} dari {tot_val:,}",
        "Pemain Test tidak ada di Train (cold-start)": f"{cold_test:,} dari {tot_test:,}",
    }, name="nilai")
    return stats, deg_player, deg_opening


if __name__ == "__main__":
    from preprocessing import chronological_split, load_and_clean

    tr, va, te = chronological_split(load_and_clean())
    g = build_graph(tr, va, te)
    print(g.data)
    print(positive_summary(g.train_pos, g.val_pos, g.test_pos), "\n")
    print(g.p_stats[PLAYER_FEATS].describe().T.round(3), "\n")
    print(graph_statistics(g)[0].to_frame())
