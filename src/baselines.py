"""Baseline pembanding: Random dan Popularity (total kemenangan di Train per warna)."""
import numpy as np


def popularity_scores(train_pos, opening2idx, num_openings):
    pop = {}
    for color in ["white", "black"]:
        counts = np.zeros(num_openings, dtype=np.float32)
        c_df = train_pos[(train_pos["color"] == color) & train_pos["opening_code"].isin(opening2idx)]
        np.add.at(counts, c_df["opening_code"].map(opening2idx).to_numpy(), c_df["wins"].to_numpy())
        pop[color] = counts
    return pop


def make_popularity_scorer(train_pos, opening2idx, num_openings):
    pop = popularity_scores(train_pos, opening2idx, num_openings)

    def popularity_scorer(players, color):
        return np.tile(pop[color], (len(players), 1))
    return popularity_scorer


def make_random_scorer(num_openings, seed=42):
    def random_scorer(players, color):
        return np.random.default_rng(seed).random((len(players), num_openings))
    return random_scorer
