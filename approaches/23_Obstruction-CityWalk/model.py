"""
Obstruction-CityWalk (Liu, Xue & Zhu, EAAI 2025) - illustrative re-implementation.

NOT the official code (no official code was found).

Coding in the survey (Table 3):
    Modalities B, P, C, Seg | psi G, Gen, F | Phi cross (ft) | T RNN, SA | g n.r. | L n.r. | P

    psi : structured and generative: a graph auto-encoder (head, body, feet)
          RECONSTRUCTS the occluded features ; local crop and global semantic
          mask (DeepLab v3+) by frozen extractors (here: features given as
          input)
    Phi : co-attention  A = softmax(F_p F_e^T)  between the pedestrian branch
          (B, P) and the environment branch (local and global context)
    T   : recurrence (B and P modelled separately over time ; LSTM on the
          global context) + multi-scale self-attentive encoder
    g   : not specified in the text (a sigmoid is used here)
    L   : cross-entropy for the graph auto-encoder ; intention loss not
          reported (a BCE is used here as a placeholder)
"""

import os
import sys

import torch
import torch.nn as nn

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from common.operators import SelfAttentionEncoder, SigmoidHead  # noqa: E402

T_OBS, D, N_PARTS, D_PART = 16, 64, 3, 12   # head, body, feet


class PartGraphAutoEncoder(nn.Module):
    """Reconstructs the occluded body parts from the visible ones."""

    def __init__(self):
        super().__init__()
        self.A = nn.Parameter(torch.ones(N_PARTS, N_PARTS) / N_PARTS)
        self.enc = nn.Linear(D_PART, D)
        self.dec = nn.Linear(D, D_PART)

    def forward(self, parts, visible):     # (B, T, 3, d), mask (B, T, 3)
        x = parts * visible.unsqueeze(-1)
        z = torch.relu(self.enc(torch.einsum("ij,btjd->btid",
                                             torch.softmax(self.A, -1), x)))
        rec = self.dec(z)
        filled = torch.where(visible.unsqueeze(-1) > 0, parts, rec)
        return filled, rec


class ObstructionCityWalk(nn.Module):
    def __init__(self):
        super().__init__()
        self.gae = PartGraphAutoEncoder()
        self.rnn_p = nn.GRU(N_PARTS * D_PART, D, batch_first=True)
        self.rnn_b = nn.GRU(4, D, batch_first=True)
        self.local = nn.Linear(512, D)
        self.rnn_g = nn.LSTM(512, D, batch_first=True)
        self.T = SelfAttentionEncoder(D, layers=2, heads=4)
        self.g = SigmoidHead(D)

    def forward(self, B, parts, visible, C_local, Seg_global):
        filled, rec = self.gae(parts, visible)
        F_p = self.rnn_p(filled.flatten(2))[0] + self.rnn_b(B)[0]  # (B, T, D)
        F_e = self.local(C_local) + self.rnn_g(Seg_global)[0]      # (B, T, D)
        A = torch.softmax(F_p @ F_e.transpose(1, 2), dim=-1)       # co-attention
        h = self.T(F_p + A @ F_e)
        return self.g(h.mean(dim=1)), rec


if __name__ == "__main__":
    torch.manual_seed(0)
    n = 2
    B = torch.randn(n, T_OBS, 4)
    parts = torch.randn(n, T_OBS, N_PARTS, D_PART)
    visible = (torch.rand(n, T_OBS, N_PARTS) > 0.3).float()   # occlusion mask
    C_local = torch.randn(n, T_OBS, 512)
    Seg_global = torch.randn(n, T_OBS, 512)
    model = ObstructionCityWalk()
    y_hat, rec = model(B, parts, visible, C_local, Seg_global)
    loss = (nn.functional.binary_cross_entropy(y_hat, torch.ones(n))
            + nn.functional.mse_loss(rec, parts))
    loss.backward()
    print(f"Obstruction-CityWalk : OK, output = {y_hat.detach().numpy().round(2)}")
