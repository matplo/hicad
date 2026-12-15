"""Sparse structure-aware transformer for particle momentum-correlation graphs."""

import math

import torch
from torch import nn


def _four_vectors(x):
    pt = x[..., 2].exp()
    energy = x[..., 3].exp()
    phi = x[..., 1]
    px, py = pt * phi.cos(), pt * phi.sin()
    pz = energy * x[..., 0].tanh()
    return energy, px, py, pz


def _pair_geometry(x):
    energy, px, py, pz = _four_vectors(x)
    momentum2 = px.square() + py.square() + pz.square()
    mass2 = (energy.square() - momentum2).clamp_min(0)
    dot = (energy[:, :, None] * energy[:, None, :] -
           px[:, :, None] * px[:, None, :] -
           py[:, :, None] * py[:, None, :] -
           pz[:, :, None] * pz[:, None, :])
    pair_mass2 = (mass2[:, :, None] + mass2[:, None, :] + 2 * dot).clamp_min(1e-8)
    k_star2 = (dot.square() - mass2[:, :, None] * mass2[:, None, :]).clamp_min(0) / pair_mass2
    q_inv = 2 * k_star2.sqrt()
    dy = (x[:, :, None, 0] - x[:, None, :, 0]).abs()
    dphi = x[:, :, None, 1] - x[:, None, :, 1]
    species = x[..., 6].round().long().clamp(0, 10)
    same_species = (species[:, :, None] == species[:, None, :]).to(x.dtype)
    both_baryons = ((x[..., 5][:, :, None] != 0) & (x[..., 5][:, None, :] != 0)).to(x.dtype)
    edge = torch.stack((
        torch.log(q_inv + 1e-4),
        dy,
        dphi.cos(),
        dphi.sin().abs(),
        same_species,
        both_baryons,
    ), dim=-1)
    return q_inv, edge


def _neighbors(x, mask, q_inv, k):
    valid = mask.squeeze(-1)
    batch, n, _ = x.shape
    pair_valid = valid[:, :, None] & valid[:, None, :]
    species = x[..., 6].round().long()
    proton_targets = (species == 1) & valid
    all_dist = q_inv.masked_fill(~pair_valid, float("inf"))
    proton_dist = q_inv.masked_fill(~(valid[:, :, None] & proton_targets[:, None, :]), float("inf"))
    count = min(k, n)
    all_ids = all_dist.topk(count, dim=-1, largest=False).indices
    proton_ids = proton_dist.topk(count, dim=-1, largest=False).indices
    all_adjacency = torch.zeros((batch, n, n), dtype=torch.bool, device=x.device)
    proton_adjacency = torch.zeros_like(all_adjacency)
    all_adjacency.scatter_(2, all_ids, True)
    proton_adjacency.scatter_(2, proton_ids, True)
    proton_adjacency &= proton_targets[:, None, :]
    adjacency = (all_adjacency | proton_adjacency) & pair_valid
    diagonal = torch.eye(n, dtype=torch.bool, device=x.device).unsqueeze(0)
    return adjacency | (diagonal & pair_valid)


class EdgeTransformerBlock(nn.Module):
    def __init__(self, dim, heads, edge_dim, dropout):
        super().__init__()
        self.heads = heads
        self.head_dim = dim // heads
        self.norm_attn = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim)
        self.edge_bias = nn.Sequential(nn.Linear(edge_dim, 32), nn.GELU(), nn.Linear(32, heads))
        self.proj = nn.Linear(dim, dim)
        self.norm_ff = nn.LayerNorm(dim)
        self.ff = nn.Sequential(nn.Linear(dim, 4 * dim), nn.GELU(), nn.Dropout(dropout),
                                nn.Linear(4 * dim, dim))
        self.dropout = nn.Dropout(dropout)

    def forward(self, h, edge, adjacency, mask):
        batch, n, dim = h.shape
        qkv = self.qkv(self.norm_attn(h)).reshape(batch, n, 3, self.heads, self.head_dim)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        logits = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        logits = logits + self.edge_bias(edge).permute(0, 3, 1, 2)
        logits = logits.masked_fill(~adjacency[:, None], -1e4)
        weights = torch.softmax(logits, dim=-1)
        msg = torch.matmul(weights, v).transpose(1, 2).reshape(batch, n, dim)
        h = h + self.dropout(self.proj(msg))
        h = h + self.dropout(self.ff(self.norm_ff(h)))
        return h * mask.to(h.dtype)


class GraphEventTransformer(nn.Module):
    """Event classifier over momentum-neighbor graphs with a proton-aware edge set."""

    def __init__(self, dim=64, depth=4, heads=4, neighbors=8, dropout=0.1):
        super().__init__()
        if dim % heads:
            raise ValueError("dim must be divisible by heads")
        self.neighbors = neighbors
        self.species_embedding = nn.Embedding(11, 8)
        self.node_embedding = nn.Sequential(nn.Linear(13, dim), nn.GELU(), nn.LayerNorm(dim))
        self.blocks = nn.ModuleList(EdgeTransformerBlock(dim, heads, 6, dropout) for _ in range(depth))
        self.pool_score = nn.Linear(dim, 1)
        self.classifier = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim), nn.GELU(),
                                        nn.Dropout(dropout), nn.Linear(dim, 2))

    def forward(self, x, mask):
        species = x[..., 6].round().long().clamp(0, 10)
        node_features = torch.cat((x[..., (0, 2, 3, 4, 5)], self.species_embedding(species)), dim=-1)
        h = self.node_embedding(node_features) * mask.to(x.dtype)
        q_inv, edge = _pair_geometry(x)
        adjacency = _neighbors(x, mask, q_inv, self.neighbors)
        for block in self.blocks:
            h = block(h, edge, adjacency, mask)
        scores = self.pool_score(h).squeeze(-1).masked_fill(~mask.squeeze(-1), -1e4)
        weights = torch.softmax(scores, dim=-1)
        pooled = torch.sum(h * weights.unsqueeze(-1), dim=1)
        return self.classifier(pooled)
