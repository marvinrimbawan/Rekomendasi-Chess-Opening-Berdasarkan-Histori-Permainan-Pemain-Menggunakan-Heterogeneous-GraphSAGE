import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import HeteroConv, SAGEConv


class HeteroGraphSAGERecommender(nn.Module):
    def __init__(self, in_player, in_opening, num_openings, metadata, hidden_dim=64, dropout=0.2):
        super().__init__()
        self.player_in = nn.Sequential(nn.Linear(in_player, hidden_dim), nn.ReLU())
        self.opening_feat_in = nn.Sequential(nn.Linear(in_opening, hidden_dim // 2), nn.ReLU())
        self.opening_id_emb = nn.Embedding(num_openings, hidden_dim // 2)

        node_types, edge_types = metadata
        self.conv1 = HeteroConv({et: SAGEConv((hidden_dim, hidden_dim), hidden_dim) for et in edge_types}, aggr="sum")
        self.conv2 = HeteroConv({et: SAGEConv((hidden_dim, hidden_dim), hidden_dim) for et in edge_types}, aggr="sum")
        self.norm1 = nn.ModuleDict({nt: nn.LayerNorm(hidden_dim) for nt in node_types})
        self.norm2 = nn.ModuleDict({nt: nn.LayerNorm(hidden_dim) for nt in node_types})
        self.drop = nn.Dropout(dropout)

        self.white_head = nn.Linear(hidden_dim, hidden_dim)
        self.black_head = nn.Linear(hidden_dim, hidden_dim)
        self.opening_bias = nn.Parameter(torch.zeros(num_openings))

    def encode(self, x_dict, edge_index_dict):
        h0 = {
            "player": self.player_in(x_dict["player"]),
            "opening": torch.cat([self.opening_feat_in(x_dict["opening"]), self.opening_id_emb.weight], dim=-1),
        }
        h1_raw = self.conv1(h0, edge_index_dict)
        h1 = {k: self.drop(self.norm1[k](F.relu(h1_raw[k]) + h0[k])) for k in h0}
        h2_raw = self.conv2(h1, edge_index_dict)
        h2 = {k: self.norm2[k](h2_raw[k] + h1[k]) for k in h1}
        return h2

    def _head(self, z_player, color):
        return self.white_head(z_player) if color == "white" else self.black_head(z_player)

    def score_edges(self, z_dict, edge_index, color):
        p_idx, o_idx = edge_index
        z_p = self._head(z_dict["player"][p_idx], color)
        return (z_p * z_dict["opening"][o_idx]).sum(dim=-1) + self.opening_bias[o_idx]

    def score_all_openings(self, z_dict, player_indices, color):
        z_p = self._head(z_dict["player"][player_indices], color)
        return z_p @ z_dict["opening"].t() + self.opening_bias.unsqueeze(0)