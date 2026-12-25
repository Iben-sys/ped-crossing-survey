"""
PedCMT (Chen et al., IEEE T-ITS 2024) - illustrative re-implementation.

NOT the official code. Official code: https://github.com/xbchen82/PedCMT

Coding in the survey (Table 3):
    Modalities B, S | psi L | Phi att, cat (ft) | T SA | g multi | L MT, unc | B+

    psi : learned MLP embedding per modality + class token (dim 128)
    T   : intra-modal self-attention over the frames (temporal attention,
          Transformer, 4 layers)
    Phi : - modality attention on the class tokens (called "cross-modal" by
            the authors): self-attention over [u_inter, r_1,0, r_2,0], only
            the output f_0 of u_inter is kept, f_0 = sum_j alpha_j V_j, then
            re-injected as class token into each branch between the temporal
            layers
          - bottleneck feature fusion frame by frame, concatenated to the
            original features (BFF, d_c = 3)
    g   : softmax (action) + regression head (final future box)
    L   : multi-task weighted by homoscedastic uncertainty ; the term
          log(sigma_1 sigma_2) plays the role of Omega
"""

import os
import sys

import torch
import torch.nn as nn

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from common.operators import ConcatFusion, PositionalEncoding  # noqa: E402

T_OBS, D, LAYERS, HEADS, D_C = 16, 128, 4, 4, 3


def layer():
    return nn.TransformerEncoderLayer(D, HEADS, 2 * D, batch_first=True)


class PedCMT(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.ModuleList([nn.Sequential(nn.Linear(d, D), nn.ReLU(),
                                                nn.Linear(D, D)) for d in (4, 1)])
        self.cls = nn.Parameter(torch.zeros(2, 1, 1, D))
        self.u_inter = nn.Parameter(torch.zeros(1, 1, D))
        self.pos = PositionalEncoding(D)
        self.layers = nn.ModuleList([nn.ModuleList([layer(), layer()])
                                     for _ in range(LAYERS)])
        self.cmsa = nn.MultiheadAttention(D, HEADS, batch_first=True)
        self.bff = nn.Linear(2 * D, D_C)   # bottleneck, frame by frame
        self.cat = ConcatFusion()
        self.act = nn.Linear(D + T_OBS * D_C, 2)
        self.box = nn.Linear(D + T_OBS * D_C, 4)
        self.log_sigma = nn.Parameter(torch.zeros(2))

    def forward(self, B, S):
        n = B.size(0)
        x = [self.pos(e(m)) for e, m in zip(self.emb, (B, S))]
        x = [torch.cat([self.cls[k].expand(n, -1, -1), x[k]], 1) for k in range(2)]
        u = self.u_inter.expand(n, -1, -1)
        for l_b, l_s in self.layers:
            x = [l_b(x[0]), l_s(x[1])]
            tokens = torch.cat([u, x[0][:, :1], x[1][:, :1]], dim=1)
            f0 = self.cmsa(tokens, tokens, tokens)[0][:, :1]   # keep f_0
            u = f0
            x = [torch.cat([f0, xk[:, 1:]], 1) for xk in x]    # re-inject
        bottleneck = self.bff(self.cat([x[0][:, 1:], x[1][:, 1:]]))
        h = self.cat([u.squeeze(1), bottleneck.flatten(1)])
        p = torch.softmax(self.act(h), dim=-1)[:, 1]
        return p, self.box(h)


def loss_fn(model, p, y, box, box_gt):
    """Homoscedastic uncertainty weighting of the two tasks."""
    l1 = nn.functional.binary_cross_entropy(p, y)
    l2 = nn.functional.mse_loss(box, box_gt)
    s1, s2 = model.log_sigma.exp()
    return l1 / (2 * s1 ** 2) + l2 / (2 * s2 ** 2) + torch.log(s1 * s2)


if __name__ == "__main__":
    torch.manual_seed(0)
    n = 2
    B = torch.randn(n, T_OBS, 4)
    S = torch.randn(n, T_OBS, 1)
    model = PedCMT()
    p, box = model(B, S)
    loss_fn(model, p, torch.ones(n), box, torch.randn_like(box)).backward()
    print(f"PedCMT : OK, output = {p.detach().numpy().round(2)}")
