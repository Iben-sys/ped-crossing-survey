"""
GTransPDM (Xie et al., IEEE SPL 2025) - illustrative re-implementation.

NOT the official code (no official code was found).

Coding in the survey (Table 3):
    Modalities P, B, S | psi G, E | Phi cat (ft) | T SA | g sigma | L CE | B

    psi : P (+ confidence score) -> 4 residual GCN blocks with learnable edges
          E (explicit, from the box):
            - positional decoupling module (PDM): frame-to-frame variation of
              the offsets of the box centre from two reference lines, and the
              area ratio R = alpha * A_t / A_(t-1) (alpha = 100) as a depth cue
            - displacement x_t - x_0 and velocity x_t - x_(t-1)
          S -> speed and acceleration
    Phi : channel concatenation at two levels: inside each encoder
          (FC + concat), then between the 3 encoders (3 x C_d = 192) + FC
    T   : Transformer (4 layers, 4 heads, dropout 0.1, positional encoding) ;
          16 frames
    g   : FC + softmax
    L   : cross-entropy, weight decay 1e-4
"""

import os
import sys

import torch
import torch.nn as nn

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from common.blocks import GraphConv  # noqa: E402
from common.operators import (ConcatFusion, SelfAttentionEncoder,  # noqa: E402
                              SoftmaxHead)

T_OBS, N_JOINTS, C_D = 16, 17, 64


def box_features(box, x_l=0.5, y_l=0.5, alpha=100.0):
    """Explicit psi from the box (x1, y1, x2, y2), normalised in [0, 1].

    P (PDM): {dx_t - dx_(t-1), dy_t - dy_(t-1), R}, with dx_t = x_t - x_l,
             dy_t = y_t - y_l (two reference lines x_l, y_l enclosing the
             region of interest) and R = alpha * A_t / A_(t-1), alpha = 100.
             The values of x_l and y_l are placeholders here.
    D:       displacement x_t - x_0 of the box centre
    V:       velocity x_t - x_(t-1) of the box centre
    Returns P (B, T, 3), D (B, T, 2), V (B, T, 2).
    """
    cx = (box[..., 0] + box[..., 2]) / 2
    cy = (box[..., 1] + box[..., 3]) / 2
    centre = torch.stack([cx, cy], -1)
    delta = torch.stack([cx - x_l, cy - y_l], -1)
    d_delta = torch.cat([torch.zeros_like(delta[:, :1]), delta.diff(dim=1)], 1)
    area = (box[..., 2] - box[..., 0]).abs() * (box[..., 3] - box[..., 1]).abs()
    prev = torch.cat([area[:, :1], area[:, :-1]], 1)
    R = (alpha * area / (prev + 1e-6)).unsqueeze(-1)
    P = torch.cat([d_delta, R], -1)
    D = centre - centre[:, :1]
    V = torch.cat([torch.zeros_like(centre[:, :1]), centre.diff(dim=1)], 1)
    return P, D, V


class PoseEncoder(nn.Module):
    """4 residual GCN blocks with learnable edges."""

    def __init__(self):
        super().__init__()
        self.inp = nn.Linear(3, C_D)
        self.blocks = nn.ModuleList([GraphConv(N_JOINTS, C_D, C_D)
                                     for _ in range(4)])

    def forward(self, P):                  # (B, T, J, 3)
        x = self.inp(P)
        for gc in self.blocks:
            x = x + gc(x)
        return x.mean(dim=2)               # (B, T, C_D)


class GTransPDM(nn.Module):
    def __init__(self):
        super().__init__()
        self.pose = PoseEncoder()
        self.fc_p, self.fc_d, self.fc_v = (nn.Linear(k, C_D) for k in (3, 2, 2))
        self.fc_pe = nn.Linear(3 * C_D, C_D)        # X_pe = FC(cat[FC(P), FC(D), FC(V)])
        self.fc_s, self.fc_acc = nn.Linear(1, C_D), nn.Linear(1, C_D)
        self.fc_ev = nn.Linear(2 * C_D, C_D)        # X_ev = FC(cat[FC(S), FC(Acc)])
        self.cat = ConcatFusion()
        self.fc = nn.Linear(3 * C_D, 3 * C_D)
        self.T = SelfAttentionEncoder(3 * C_D, layers=4, heads=4, dropout=0.1)
        self.g = SoftmaxHead(3 * C_D)

    def forward(self, P, box, S):
        Pd, Dd, Vd = box_features(box)
        x_pe = self.fc_pe(self.cat([self.fc_p(Pd), self.fc_d(Dd), self.fc_v(Vd)]))
        acc = torch.cat([torch.zeros_like(S[:, :1]), S.diff(dim=1)], 1)
        x_ev = self.fc_ev(self.cat([self.fc_s(S), self.fc_acc(acc)]))
        h = self.cat([x_pe, x_ev, self.pose(P)])        # 3 x C_D = 192
        h = self.T(self.fc(h))
        return self.g(h[:, -1])


if __name__ == "__main__":
    torch.manual_seed(0)
    n = 2
    P = torch.randn(n, T_OBS, N_JOINTS, 3)
    box = torch.rand(n, T_OBS, 4)
    S = torch.randn(n, T_OBS, 1)
    model = GTransPDM()
    y_hat = model(P, box, S)
    nn.functional.binary_cross_entropy(y_hat, torch.ones(n)).backward()
    print(f"GTransPDM : OK, output = {y_hat.detach().numpy().round(2)}")
