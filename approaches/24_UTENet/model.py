"""
UTENet (Chen et al., IEEE TIM 2025) - illustrative re-implementation.

NOT the official code (no official code was found).

Coding in the survey (Table 3):
    Modalities B, S | psi L | Phi cross (ft); ens (dc) | T SA | g multi | L unc | B+

    psi : learned embedding by 1D convolutions (kernel 1, BN, ReLU)
    T   : self-attention per stream (Transformer, 3 layers, 8 heads,
          dim 64, positional encoding, dropout 0.1); temporal aggregation:
          MLP along the time dimension, tanh, MLP compressing it to one value
    Phi : two levels
          - feature level : cross-attention in both directions between the
                            box and speed streams, F = MLP([F_12 ; F_21])
          - decision level: uncertainty-guided ensemble
                            p~ = sum_k w_k p_k,  sum_k w_k = 1
    g   : 3 MLP heads (box, speed, fusion) + softmax
    L   : sum_k w_k^2 L_k - log prod_k w_k   (L_k : BCE)
          the term -log prod_k w_k plays the role of Omega
    Observation length depends on the dataset: 8 frames (PIE), 24 (JAAD).
"""

import os
import sys

import torch
import torch.nn as nn

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from common.operators import (CrossAttention, SelfAttentionEncoder,  # noqa: E402
                              SoftmaxHead)

D, LAYERS, HEADS = 64, 3, 8
T_OBS = {"PIE": 8, "JAAD": 24}


class Embedding(nn.Module):
    """psi: 1D convolution with kernel 1, batch norm, ReLU."""

    def __init__(self, d_in):
        super().__init__()
        self.net = nn.Sequential(nn.Conv1d(d_in, D, 1), nn.BatchNorm1d(D),
                                 nn.ReLU())

    def forward(self, x):                  # (B, T, d_in) -> (B, T, D)
        return self.net(x.transpose(1, 2)).transpose(1, 2)


class TemporalAggregation(nn.Module):
    """MLP along the time dimension, tanh, then a second MLP that compresses
    the time dimension to one value per feature."""

    def __init__(self, t_obs):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(t_obs, t_obs), nn.Tanh(),
                                 nn.Linear(t_obs, 1))

    def forward(self, h):                  # (B, T, D) -> (B, D)
        return self.net(h.transpose(1, 2)).squeeze(-1)


class UTENet(nn.Module):
    def __init__(self, t_obs):
        super().__init__()
        self.emb_b, self.emb_s = Embedding(4), Embedding(1)
        self.sa_b = SelfAttentionEncoder(D, LAYERS, HEADS)
        self.sa_s = SelfAttentionEncoder(D, LAYERS, HEADS)
        self.cross_bs = CrossAttention(D, HEADS)       # Phi, feature level
        self.cross_sb = CrossAttention(D, HEADS)
        self.mlp_f = nn.Sequential(nn.Linear(2 * D, D), nn.ReLU())
        self.agg_b = TemporalAggregation(t_obs)
        self.agg_s = TemporalAggregation(t_obs)
        self.agg_f = TemporalAggregation(t_obs)
        self.heads = nn.ModuleList([SoftmaxHead(D, hidden=D) for _ in range(3)])
        self.w_logits = nn.Parameter(torch.zeros(3))   # ensemble weights

    def weights(self):
        return torch.softmax(self.w_logits, dim=0)     # sum_k w_k = 1

    def forward(self, B, S):
        h_b = self.sa_b(self.emb_b(B))
        h_s = self.sa_s(self.emb_s(S))
        f_12 = self.cross_bs(h_b, h_s)     # box queries, speed keys/values
        f_21 = self.cross_sb(h_s, h_b)     # speed queries, box keys/values
        h_f = self.mlp_f(torch.cat([f_12, f_21], dim=-1))  # concat + MLP
        u = [self.agg_b(h_b), self.agg_s(h_s), self.agg_f(h_f)]
        p = torch.stack([g(uk) for g, uk in zip(self.heads, u)], dim=-1)
        p_ens = (p * self.weights()).sum(dim=-1)       # Phi, decision level
        return p_ens, p


def loss_fn(model, p, y):
    """sum_k w_k^2 BCE_k - log prod_k w_k (uncertainty weighting)."""
    w = model.weights()
    losses = torch.stack([nn.functional.binary_cross_entropy(p[:, k], y)
                          for k in range(3)])
    return (w ** 2 * losses).sum() - torch.log(w).sum()


if __name__ == "__main__":
    torch.manual_seed(0)
    n, t = 2, T_OBS["PIE"]
    B = torch.randn(n, t, 4)
    S = torch.randn(n, t, 1)
    model = UTENet(t)
    p_ens, p = model(B, S)
    loss = loss_fn(model, p, torch.ones(n))
    print(f"UTENet : OK, output = {p_ens.detach().numpy().round(2)}, "
          f"ensemble weights = {model.weights().detach().numpy().round(2)}")
