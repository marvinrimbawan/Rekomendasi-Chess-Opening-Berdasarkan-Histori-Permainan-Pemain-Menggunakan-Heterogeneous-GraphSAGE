"""Tahap 1 -- pembersihan data, split kronologis 80/10/10, interaksi pemain-opening.

Jalankan dari root repo:  python src/preprocessing.py
Keluaran: data/processed/splits.pkl  (dibaca graph_builder, eda, dst.)
"""
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import CFG, DATA_PATH, SPLITS_PKL, ensure_dirs  # noqa: E402

KOLOM_WAJIB = ["white_user", "black_user", "white_rating", "black_rating",
               "winner", "opening_code", "end_time"]


def load_and_clean(path=DATA_PATH, min_ply=CFG["min_ply"]):
    """Muat games.csv lalu bersihkan. Mengembalikan (df_bersih, ringkasan)."""
    raw_df = pd.read_csv(path)
    df = raw_df.dropna(subset=KOLOM_WAJIB).copy()
    n_after_na = len(df)

    # 'rated' bisa terbaca sebagai bool atau string -> seragamkan
    df["rated"] = df["rated"].astype(str).str.strip().str.lower().isin(["true", "1"])
    df["ply_count"] = df["moves"].fillna("").astype(str).str.split().str.len()
    df["winner"] = df["winner"].astype(str).str.lower()

    n_rated = int(df["rated"].sum())
    df = df[df["rated"] & (df["ply_count"] >= min_ply) & df["winner"].isin(["white", "black", "draw"])]
    df = df.sort_values("end_time", kind="stable").reset_index(drop=True)

    all_players = pd.concat([df["white_user"], df["black_user"]])
    ringkas = pd.Series({
        "Baris awal": len(raw_df),
        "Setelah buang missing": n_after_na,
        "Rated": n_rated,
        "Setelah filter rated & ply >= 4": len(df),
        "Pemain unik": int(all_players.nunique()),
        "Pemain dengan >= 10 game": int((all_players.value_counts() >= 10).sum()),
        "Kode ECO unik": int(df["opening_code"].nunique()),
        "Nama opening unik": int(df["opening_name"].nunique()),
    }, name="jumlah")
    return raw_df, df, ringkas


def chrono_split(df, train_ratio=CFG["train_ratio"], val_ratio=CFG["val_ratio"]):
    """Split berdasarkan WAKTU (df sudah terurut end_time) agar tidak ada kebocoran data."""
    n = len(df)
    train_end = int(train_ratio * n)
    val_end = int((train_ratio + val_ratio) * n)
    return df.iloc[:train_end].copy(), df.iloc[train_end:val_end].copy(), df.iloc[val_end:].copy()


def split_summary(train_df, val_df, test_df):
    to_date = lambda s: pd.to_datetime(s, unit="s").strftime("%Y-%m-%d")
    return pd.DataFrame({
        "jumlah game": [len(x) for x in (train_df, val_df, test_df)],
        "mulai": [to_date(x["end_time"].min()) for x in (train_df, val_df, test_df)],
        "selesai": [to_date(x["end_time"].max()) for x in (train_df, val_df, test_df)],
    }, index=["Train", "Validation", "Test"])


def expand_interactions(sub_df):
    """Satu game -> dua interaksi (putih & hitam) + skor Elo dan residual."""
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


def aggregate_positive(inter_df, min_wins=CFG["min_wins_positive"]):
    """Agregasi per (pemain, warna, opening); positif bila pernah menang >= min_wins kali."""
    agg = inter_df.groupby(["player", "color", "opening_code"], as_index=False).agg(
        games=("score", "count"),
        wins=("win", "sum"),
        avg_score=("score", "mean"),
        avg_residual=("residual", "mean"),
    )
    return agg[agg["wins"] >= min_wins].reset_index(drop=True)


def pos_summary(train_pos, val_pos, test_pos):
    xs = (train_pos, val_pos, test_pos)
    return pd.DataFrame({
        "total edge positif": [len(x) for x in xs],
        "white": [(x["color"] == "white").sum() for x in xs],
        "black": [(x["color"] == "black").sum() for x in xs],
        "pemain": [x["player"].nunique() for x in xs],
    }, index=["Train", "Validation", "Test"])


def run_preprocessing(path=DATA_PATH, save=True):
    """Seluruh tahap 1. Mengembalikan dict (isinya yang disimpan ke splits.pkl)."""
    raw_df, df, ringkas = load_and_clean(path)
    train_df, val_df, test_df = chrono_split(df)
    train_int, val_int, test_int = (expand_interactions(x) for x in (train_df, val_df, test_df))
    train_pos, val_pos, test_pos = (aggregate_positive(x) for x in (train_int, val_int, test_int))
    out = {
        "df": df, "train_df": train_df, "val_df": val_df, "test_df": test_df,
        "train_int": train_int, "val_int": val_int, "test_int": test_int,
        "train_pos": train_pos, "val_pos": val_pos, "test_pos": test_pos,
        "ringkasan": ringkas, "n_raw": len(raw_df), "cfg": dict(CFG),
    }
    if save:
        ensure_dirs()
        with open(SPLITS_PKL, "wb") as f:
            pickle.dump(out, f)
    return out


def load_splits(path=SPLITS_PKL):
    with open(path, "rb") as f:
        return pickle.load(f)


if __name__ == "__main__":
    d = run_preprocessing()
    print(d["ringkasan"].to_string())
    print(split_summary(d["train_df"], d["val_df"], d["test_df"]).to_string())
    print(f"Interaksi  train/val/test : {len(d['train_int']):,} / {len(d['val_int']):,} / {len(d['test_int']):,}")
    print(pos_summary(d["train_pos"], d["val_pos"], d["test_pos"]).to_string())
    print(f"Tersimpan: {SPLITS_PKL}")
