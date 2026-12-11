"""Akuisisi data dari API publik Chess.com (contoh: pemain sumber -> arsip bulanan).

Catatan: scraping skala besar yang dipakai untuk dataset utama (57 berkas CSV) ada di
notebooks/01_scraping_rating_elo.ipynb dan 02_scraping_username.ipynb. Modul ini memuat
parser PGN dan scraper sederhana yang sama alurnya, agar bisa dipanggil dari modul lain.

Chess.com mewajibkan kontak di User-Agent. Email dibaca dari environment variable
CONTACT_EMAIL, JANGAN ditulis di kode / repo.
    Windows (PowerShell): $env:CONTACT_EMAIL="nama@contoh.com"
    Linux/Mac            : export CONTACT_EMAIL=nama@contoh.com
Jalankan: python src/scraping.py
"""
import os
import re
import sys
import time
from pathlib import Path

import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import DATA_PATH  # noqa: E402

SEED_PLAYERS = ["MagnusCarlsen", "Hikaru", "FabianoCaruana", "AnishGiri", "LevonAronian", "nihalsarin"]
MAX_MONTHS_PER_PLAYER = 12   # ambil 12 arsip bulanan terakhir per pemain

_MOVE_NUM = re.compile(r"^\d+\.+$")
_RESULTS = {"1-0", "0-1", "1/2-1/2", "*"}


def make_headers():
    email = os.environ.get("CONTACT_EMAIL", "").strip()
    if "@" not in email:
        raise ValueError("Set environment variable CONTACT_EMAIL dulu (dipakai di User-Agent Chess.com).")
    return {"User-Agent": f"UnesaGSD-Kelompok6 (contact: {email})"}


def pgn_header(pgn: str, key: str) -> str:
    m = re.search(rf'\[{key} "([^"]*)"\]', pgn)
    return m.group(1) if m else ""


def pgn_moves(pgn: str) -> str:
    """Ambil langkah SAN dari PGN: buang header, komentar {...}, nomor langkah, dan hasil akhir."""
    body = pgn.split("\n\n", 1)[-1]
    body = re.sub(r"\{[^}]*\}", " ", body)
    body = re.sub(r"\([^)]*\)", " ", body)
    tokens = [t for t in body.split() if not _MOVE_NUM.match(t) and t not in _RESULTS]
    tokens = [re.sub(r"^\d+\.+", "", t) for t in tokens]
    return " ".join(t for t in tokens if t)


def parse_game(g: dict):
    pgn = g.get("pgn", "")
    if g.get("rules") != "chess" or not pgn:
        return None
    result = pgn_header(pgn, "Result")
    winner = {"1-0": "white", "0-1": "black", "1/2-1/2": "draw"}.get(result)
    eco_url = pgn_header(pgn, "ECOUrl")
    return {
        "game_id": g.get("uuid") or g.get("url", "").rstrip("/").split("/")[-1],
        "end_time": g.get("end_time"),
        "speed": g.get("time_class"),
        "time_control": g.get("time_control"),
        "rated": g.get("rated"),
        "winner": winner,
        "white_user": g["white"]["username"],
        "white_rating": g["white"].get("rating"),
        "black_user": g["black"]["username"],
        "black_rating": g["black"].get("rating"),
        "opening_code": pgn_header(pgn, "ECO") or None,
        "opening_name": eco_url.rstrip("/").split("/")[-1].replace("-", " ") if eco_url else None,
        "moves": pgn_moves(pgn),
    }


def scrape_chesscom(players=SEED_PLAYERS, max_months=MAX_MONTHS_PER_PLAYER, sleep=0.5, headers=None, http=requests):
    headers = headers or make_headers()
    rows = []
    for user in players:
        r = http.get(f"https://api.chess.com/pub/player/{user.lower()}/games/archives", headers=headers, timeout=30)
        if r.status_code != 200:
            print(f"  lewati {user}: HTTP {r.status_code}")
            continue
        for url in r.json().get("archives", [])[-max_months:]:
            resp = http.get(url, headers=headers, timeout=30)
            if resp.status_code == 200:
                rows += [x for x in (parse_game(g) for g in resp.json().get("games", [])) if x]
            time.sleep(sleep)   # sopan terhadap server
        print(f"  {user}: total sementara {len(rows):,} game")
    return pd.DataFrame(rows).drop_duplicates("game_id")


if __name__ == "__main__":
    games = scrape_chesscom()
    out = DATA_PATH.with_name("games_scrape_contoh.csv")   # tidak menimpa games.csv utama
    games.to_csv(out, index=False)
    print(f"Tersimpan {len(games):,} game -> {out}")
