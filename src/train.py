import json
import time

import numpy as np
import torch
import torch.nn.functional as F

from config import DEVICE, ARTIFACT_DIR, set_seed, make_dirs
from metrics import evaluate_ranking

RELATIONS = [("white", "plays_white"), ("black", "plays_black")]


def with_reverse_edges(edge_dict):
    full = dict(edge_dict)
    full[("opening", "rev_plays_white", "player")] = edge_dict[("player", "plays_white", "opening")].flip(0)
    full[("opening", "rev_plays_black", "player")] = edge_dict[("player", "plays_black", "opening")].flip(0)
    return full


def build_pos_sets(edge_dict):
    out = {"white": {}, "black": {}}
    for color, rel in RELATIONS:
        ei = edge_dict[("player", rel, "opening")].numpy()
        for p, o in zip(ei[0], ei[1]):
            out[color].setdefault(int(p), set()).add(int(o))
    return out


def sample_negatives(p_indices, color, num_neg, train_pos_sets, num_openings):
    pos_map = train_pos_sets[color]
    p_np = p_indices.cpu().numpy()
    negs = np.random.randint(0, num_openings, size=(len(p_np), num_neg))
    for i, p in enumerate(p_np):
        known = pos_map.get(int(p), set())
        if known and len(known) < num_openings:
            for j in range(num_neg):
                while negs[i, j] in known:
                    negs[i, j] = np.random.randint(0, num_openings)
    return torch.tensor(negs, dtype=torch.long, device=p_indices.device)


def make_scorer(model, z_dict):
    @torch.no_grad()
    def scorer(players, color):
        p_t = torch.tensor(players, dtype=torch.long, device=DEVICE)
        return model.score_all_openings(z_dict, p_t, color=color).cpu().numpy()
    return scorer


def train(model, data, cfg, train_pos_sets, val_gt):
    set_seed(cfg["seed"])
    make_dirs()
    model = model.to(DEVICE)
    num_openings = data["opening"].num_nodes

    x_dict = {k: v.to(DEVICE) for k, v in data.x_dict.items()}
    full_mp = {k: v.to(DEVICE) for k, v in data.edge_index_dict.items()}
    train_edges = {("player", rel, "opening"): data[("player", rel, "opening")].edge_index for _, rel in RELATIONS}

    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    history = {"epoch": [], "loss": [], "val_ndcg10": [], "val_recall10": [], "val_auc": []}
    best_val_ndcg, best_epoch, best_state = -1.0, 0, None

    t0 = time.time()
    for epoch in range(1, cfg["epochs"] + 1):
        model.train()
        optimizer.zero_grad()

        mp_raw, sup_raw = {}, {}
        for color, rel in RELATIONS:
            ei = train_edges[("player", rel, "opening")]
            perm = torch.randperm(ei.size(1))
            cut = int(cfg["mp_ratio"] * ei.size(1))
            mp_raw[("player", rel, "opening")] = ei[:, perm[:cut]].to(DEVICE)
            sup_raw[color] = ei[:, perm[cut:]].to(DEVICE)

        z_dict = model.encode(x_dict, with_reverse_edges(mp_raw))

        loss = 0.0
        for color in ["white", "black"]:
            sup_ei = sup_raw[color]
            pos_s = model.score_edges(z_dict, sup_ei, color=color)
            neg_o = sample_negatives(sup_ei[0], color, cfg["num_neg"], train_pos_sets, num_openings)
            p_rep = sup_ei[0].unsqueeze(1).expand(-1, cfg["num_neg"]).reshape(-1)
            neg_s = model.score_edges(z_dict, torch.stack([p_rep, neg_o.reshape(-1)]), color=color).view(-1, cfg["num_neg"])
            loss = loss + (-F.logsigmoid(pos_s.unsqueeze(1) - neg_s).mean())
        loss = loss / 2.0
        loss.backward()
        optimizer.step()

        if epoch == 1 or epoch % cfg["eval_every"] == 0:
            model.eval()
            with torch.no_grad():
                z_eval = model.encode(x_dict, full_mp)
            val_res = evaluate_ranking(make_scorer(model, z_eval), val_gt, train_pos_sets, num_openings)
            history["epoch"].append(epoch)
            history["loss"].append(float(loss.item()))
            history["val_ndcg10"].append(val_res["NDCG@10"])
            history["val_recall10"].append(val_res["Recall@10"])
            history["val_auc"].append(val_res["AUC"])
            if val_res["NDCG@10"] > best_val_ndcg:
                best_val_ndcg, best_epoch = val_res["NDCG@10"], epoch
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            print(f"Epoch {epoch:3d} | Loss {loss.item():.4f} | Val Recall@10 {val_res['Recall@10']:.4f} | "
                  f"Val NDCG@10 {val_res['NDCG@10']:.4f} | Val AUC {val_res['AUC']:.4f}")

    if best_state is None:
        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    torch.save(best_state, ARTIFACT_DIR / "best_model.pt")
    history["best_epoch"], history["best_val_ndcg10"] = best_epoch, best_val_ndcg
    with open(ARTIFACT_DIR / "history.json", "w") as f:
        json.dump({"config": cfg, **history}, f, indent=2)
    print(f"Selesai {time.time() - t0:.1f} detik. Terbaik: epoch {best_epoch}, Val NDCG@10 = {best_val_ndcg:.4f}")
    return model, history