"""
PedFormer (Rasouli & Kotseruba, ICRA 2023) - illustrative re-implementation.

NOT the official code (no official code was found).

Coding in the survey (Table 3):
    Modalities B, S, Seg | psi L, F | Phi cross (ft) | T SA | g step | L MT, w | B+

    psi : B (coordinates + pedestrian velocity) and S (speed, v_x, v_z) ->
          embedding layers (64) + positional encoding
          Seg -> segmented scene at time t (pre-trained on Cityscapes), cut
          into 12 x 12 patches, attended by multi-head attention (SAIM)
          queried by the pedestrian / vehicle dynamics (shared LSTM)
          No crop of the pedestrian.
    Phi : pairwise cross-modal attention: for each modality, one unit in
          which the query comes from another modality ; outputs concatenated;
          the SAIM interaction encoding is added
    T   : Transformer (2 layers, self-attention) on the cross-modal output
    g   : action: linear + sigmoid at each step, averaged over time (GAP)
    L   : multi-task  w_l L_traj + w_a L_act + w_dl L_dl
          (trajectory, action, discrete location), class weights,
          w_l = 0.6 (PIE) / 0.5 (JAAD)
"""

import os
import sys

import torch
import torch.nn as nn

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from common.operators import (ConcatFusion, CrossAttention,  # noqa: E402
                              PositionalEncoding, SelfAttentionEncoder)

T_OBS, D, HEADS = 16, 64, 4
T_FUT, N_PATCHES, D_PATCH = 45, 48, 12 * 12 * 4


class SAIM(nn.Module):
    """Scene attention queried by the dynamics (shared LSTM)."""

    def __init__(self):
        super().__init__()
        self.lstm = nn.LSTM(2 * D, D, batch_first=True)
        self.patch = nn.Linear(D_PATCH, D)
        self.att = nn.MultiheadAttention(D, HEADS, batch_first=True)

    def forward(self, e_b, e_s, patches):
        q, _ = self.lstm(torch.cat([e_b, e_s], -1))      # (B, T, D)
        kv = self.patch(patches)                         # (B, N, D)
        out, _ = self.att(q, kv, kv)
        return out


class PedFormer(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb_b = nn.Linear(6, D)       # box (4) + velocity (2)
        self.emb_s = nn.Linear(3, D)       # speed, v_x, v_z
        self.pos = PositionalEncoding(D)
        self.cross_b = CrossAttention(D, HEADS)   # query from S, keys from B
        self.cross_s = CrossAttention(D, HEADS)   # query from B, keys from S
        self.cat = ConcatFusion()
        self.proj = nn.Linear(2 * D, D)
        self.saim = SAIM()
        self.T = SelfAttentionEncoder(D, layers=2, heads=HEADS)
        self.act = nn.Linear(D, 1)         # g: per-step action
        self.traj = nn.Linear(D * T_OBS, T_FUT * 4)  # auxiliary task

    def forward(self, B, S, patches):
        e_b, e_s = self.pos(self.emb_b(B)), self.pos(self.emb_s(S))
        h = self.proj(self.cat([self.cross_b(e_s, e_b), self.cross_s(e_b, e_s)]))
        h = self.T(h + self.saim(e_b, e_s, patches))
        p_steps = torch.sigmoid(self.act(h)).squeeze(-1)  # (B, T)
        y_hat = p_steps.mean(dim=1)                       # pooled over time
        traj = self.traj(h.flatten(1)).view(-1, T_FUT, 4)
        return y_hat, traj


def loss_fn(y_hat, y, traj, traj_gt, w_l=0.6, w_a=1.0):
    """Multi-task loss (the discrete-location term is omitted here)."""
    l_act = nn.functional.binary_cross_entropy(y_hat, y)
    l_traj = nn.functional.mse_loss(traj, traj_gt)
    return w_l * l_traj + w_a * l_act


if __name__ == "__main__":
    torch.manual_seed(0)
    n = 2
    B = torch.randn(n, T_OBS, 6)
    S = torch.randn(n, T_OBS, 3)
    patches = torch.randn(n, N_PATCHES, D_PATCH)
    model = PedFormer()
    y_hat, traj = model(B, S, patches)
    loss_fn(y_hat, torch.ones(n), traj, torch.randn_like(traj)).backward()
    print(f"PedFormer : OK, output = {y_hat.detach().numpy().round(2)}")
