"""Tahap 2 -- EDA: distribusi, imbalance opening, outlier, Elo residual, sparsity & cold-start.

Semua fungsi mengembalikan angka/figur dan menyimpan gambar ke results/figures.
Jalankan dari root repo:  python src/eda.py
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import save_fig, show  # noqa: E402


def missing_table(raw_df):
    return pd.DataFrame({"missing": raw_df.isnull().sum(), "persen (%)": (raw_df.isnull().mean() * 100).round(3)})


def plot_distribusi(df, do_show=True):
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.4))
    top_openings = df["opening_code"].value_counts().head(12)[::-1]
    axes[0].barh(top_openings.index, top_openings.values, color="#3b82f6")
    axes[0].set_title("Top 12 kode ECO terbanyak")
    axes[0].set_xlabel("Jumlah pertandingan")
    axes[0].grid(axis="x", alpha=0.25)

    ratings = pd.concat([df["white_rating"], df["black_rating"]])
    axes[1].hist(ratings, bins=40, color="#10b981", alpha=0.85, edgecolor="white")
    axes[1].axvline(ratings.mean(), color="#ef4444", linestyle="--", label=f"Rata-rata = {ratings.mean():.0f}")
    axes[1].set_title("Distribusi rating pemain")
    axes[1].set_xlabel("Rating")
    axes[1].legend()
    axes[1].grid(alpha=0.25)

    hasil = df["winner"].value_counts(normalize=True).reindex(["white", "draw", "black"]) * 100
    axes[2].bar(hasil.index, hasil.values, color=["#f59e0b", "#94a3b8", "#1e293b"])
    axes[2].set_title("Proporsi hasil pertandingan (%)")
    for i, v in enumerate(hasil.values):
        axes[2].text(i, v + 0.5, f"{v:.1f}%", ha="center")
    axes[2].grid(axis="y", alpha=0.25)
    plt.tight_layout()
    save_fig(fig, "eda_distribusi")
    show(fig) if do_show else plt.close(fig)


def gini(x):
    x = np.sort(np.asarray(x, dtype=float))
    n = len(x)
    return float((2 * np.arange(1, n + 1) - n - 1).dot(x) / (n * x.sum()))


def imbalance_stats(df):
    freq = df["opening_code"].value_counts()
    return {
        "n_eco": len(freq),
        "top10_share": float(freq.head(10).sum() / freq.sum() * 100),
        "gini": gini(freq.values),
        "n_rare": int((freq < 10).sum()),
        "pct_rare": float((freq < 10).mean() * 100),
        "freq": freq,
    }


def plot_imbalance(df, do_show=True):
    st = imbalance_stats(df)
    freq = st["freq"]
    print(f"Jumlah kode ECO           : {st['n_eco']}")
    print(f"Top-10 share              : {st['top10_share']:.1f}% pertandingan")
    print(f"Koefisien Gini frekuensi  : {st['gini']:.3f}")
    print(f"Opening dipakai < 10 kali : {st['n_rare']} kode ({st['pct_rare']:.1f}%)")

    fig, ax = plt.subplots(1, 2, figsize=(13, 4))
    ax[0].plot(np.arange(1, len(freq) + 1), freq.values, color="#3b82f6")
    ax[0].set_yscale("log")
    ax[0].set_title("Frekuensi opening per peringkat (skala log)")
    ax[0].set_xlabel("Peringkat opening")
    ax[0].set_ylabel("Jumlah pertandingan")
    ax[0].grid(alpha=0.25)
    cum = freq.cumsum() / freq.sum() * 100
    ax[1].plot(np.arange(1, len(freq) + 1) / len(freq) * 100, cum.values, color="#8b5cf6")
    ax[1].plot([0, 100], [0, 100], "--", color="#94a3b8", label="Merata sempurna")
    ax[1].set_title("Kurva kumulatif penggunaan opening")
    ax[1].set_xlabel("% opening (dari terpopuler)")
    ax[1].set_ylabel("% pertandingan")
    ax[1].legend()
    ax[1].grid(alpha=0.25)
    plt.tight_layout()
    save_fig(fig, "eda_imbalance")
    show(fig) if do_show else plt.close(fig)
    return st


def plot_outlier(df, do_show=True):
    ratings = pd.concat([df["white_rating"], df["black_rating"]])
    all_players = pd.concat([df["white_user"], df["black_user"]])
    q1, q3 = ratings.quantile([0.25, 0.75])
    iqr = q3 - q1
    lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    n_out = int(((ratings < lo) | (ratings > hi)).sum())
    gpp = all_players.value_counts()
    print(f"Rating: Q1={q1:.0f}, Q3={q3:.0f}, batas IQR=[{lo:.0f}, {hi:.0f}]")
    print(f"Rating di luar batas IQR: {n_out:,} dari {len(ratings):,} ({n_out / len(ratings) * 100:.2f}%)")
    print(f"Game per pemain: median={gpp.median():.0f}, maks={gpp.max():,}, "
          f"pemain dengan 1 game={int((gpp == 1).sum()):,}")

    fig, ax = plt.subplots(1, 2, figsize=(13, 3.8))
    ax[0].boxplot(ratings, vert=False, widths=0.5)
    ax[0].set_title("Boxplot rating pemain")
    ax[0].set_xlabel("Rating")
    ax[1].hist(np.log1p(gpp), bins=40, color="#f59e0b", edgecolor="white")
    ax[1].set_title("Distribusi log(1 + jumlah game per pemain)")
    ax[1].set_xlabel("log1p(jumlah game)")
    for a in ax:
        a.grid(alpha=0.25)
    plt.tight_layout()
    save_fig(fig, "eda_outlier")
    show(fig) if do_show else plt.close(fig)
    return {"q1": q1, "q3": q3, "lo": lo, "hi": hi, "n_out": n_out, "games_per_player": gpp}


def plot_elo_residual(train_int, min_games=30, do_show=True):
    """Analisis DESKRIPTIF (bukan label): opening mana yang membuat pemain di atas ekspektasi rating."""
    res_open = (train_int.groupby(["opening_code", "color"])
                .agg(games=("residual", "size"), mean_residual=("residual", "mean"), win_rate=("win", "mean"))
                .reset_index())
    res_open = res_open[res_open["games"] >= min_games]
    fig, ax = plt.subplots(1, 3, figsize=(18, 4.4))
    ax[0].hist(train_int["residual"], bins=50, color="#64748b", edgecolor="white")
    ax[0].axvline(0, color="#ef4444", linestyle="--")
    ax[0].set_title(f"Distribusi residual Elo (Train), rata-rata = {train_int['residual'].mean():.3f}")
    ax[0].set_xlabel("Skor aktual - Expected Elo")
    for i, color in enumerate(["white", "black"]):
        top = res_open[res_open["color"] == color].nlargest(10, "mean_residual")[::-1]
        ax[i + 1].barh(top["opening_code"], top["mean_residual"], color="#f59e0b" if color == "white" else "#1e293b")
        ax[i + 1].set_title(f"10 opening dengan residual tertinggi ({color}, >= {min_games} game)")
        ax[i + 1].set_xlabel("Rata-rata residual")
    for a in ax:
        a.grid(alpha=0.25)
    plt.tight_layout()
    save_fig(fig, "elo_residual")
    show(fig) if do_show else plt.close(fig)
    return res_open


def sparsity_stats(train_int, train_pos, val_pos, test_pos):
    """Sparsity pasangan unik (pemain, opening), derajat node, dan cold-start Val/Test."""
    n_players = train_int["player"].nunique()
    n_openings = train_int["opening_code"].nunique()
    pairs = train_pos[["player", "opening_code"]].drop_duplicates()
    density = len(pairs) / (n_players * n_openings)
    # derajat dihitung dari edge (white + black), sama seperti notebook panduan
    deg_player = train_pos.groupby("player").size().reindex(sorted(train_int["player"].unique()), fill_value=0)
    deg_opening = train_pos.groupby("opening_code").size().reindex(sorted(train_int["opening_code"].unique()), fill_value=0)
    train_players = set(train_int["player"])

    def cold(pos):
        ps = set(pos["player"])
        return len(ps - train_players), len(ps)

    cv, tv = cold(val_pos)
    ct, tt = cold(test_pos)
    stats = pd.Series({
        "Node player": n_players,
        "Node opening": n_openings,
        "Edge plays_white": int((train_pos["color"] == "white").sum()),
        "Edge plays_black": int((train_pos["color"] == "black").sum()),
        "Pasangan pemain-opening unik": len(pairs),
        "Density (%)": round(density * 100, 4),
        "Sparsity (%)": round((1 - density) * 100, 4),
        "Rata-rata derajat player": round(float(deg_player.mean()), 2),
        "Rata-rata derajat opening": round(float(deg_opening.mean()), 2),
        "Pemain Val tidak ada di Train (cold-start)": f"{cv:,} dari {tv:,}",
        "Pemain Test tidak ada di Train (cold-start)": f"{ct:,} dari {tt:,}",
    }, name="nilai")
    return stats, deg_player.to_numpy(), deg_opening.to_numpy()


def plot_degree(deg_player, deg_opening, do_show=True):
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
    plt.tight_layout()
    save_fig(fig, "graf_derajat")
    show(fig) if do_show else plt.close(fig)


def run_eda(splits, do_show=False):
    df = splits["df"]
    plot_distribusi(df, do_show)
    plot_imbalance(df, do_show)
    plot_outlier(df, do_show)
    plot_elo_residual(splits["train_int"], do_show=do_show)
    stats, dp, do = sparsity_stats(splits["train_int"], splits["train_pos"], splits["val_pos"], splits["test_pos"])
    plot_degree(dp, do, do_show)
    return stats


if __name__ == "__main__":
    import matplotlib
    matplotlib.use("Agg")
    from src.preprocessing import load_splits
    stats = run_eda(load_splits())
    print(stats.to_string())
