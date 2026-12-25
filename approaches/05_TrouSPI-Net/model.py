"""
TrouSPI-Net (Gesnouin et al., IEEE FG 2021) - illustrative re-implementation.

NOT the official code (no official code was found).

Coding in the survey (Table 3):
    Modalities P, B, S | psi F, E | Phi att (lt) | T TC, RNN | g sigma | L wCE | B

    psi : P (OpenPose) under two forms
            - pseudo-image (16, 18, 2)
            - explicit joint-to-joint Euclidean distances (JCD, (16, 153))
          B, S raw (S on PIE only)
    T   : parallel atrous convolutions (3 temporal resolutions) + CBAM on the
          pseudo-image, the 3 branches are added ; U-GRU (64 units) + temporal attention for JCD, B, S
    Phi : modality attention (as in PCPA) on the outputs of the branches
    g   : dense layer + sigmoid
    L   : class-weighted binary cross-entropy (inverse frequencies),
          L2 = 0.001 on the final layer, dropout 0.5
"""

import os
import sys

import torch
import torch.nn as nn

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from common.operators import (ModalityAttention, Recurrent,  # noqa: E402
                              SigmoidHead, TemporalAttention)

T_OBS, N_JOINTS, D = 16, 18, 64


def joint_distances(P):
    """Explicit psi: pairwise distances between joints, (B, T, 153)."""
    i, j = torch.triu_indices(N_JOINTS, N_JOINTS, offset=1)
    return (P[:, :, i] - P[:, :, j]).norm(dim=-1)


class AtrousBranch(nn.Module):
    """Parallel atrous temporal convolutions on the pose pseudo-image."""

    def __init__(self):
        super().__init__()
        self.convs = nn.ModuleList([
            nn.Conv2d(2, D, (3, 1), padding=(r, 0), dilation=(r, 1))
            for r in (1, 2, 4)])
        self.channel_att = nn.Sequential(  # channel part of CBAM
            nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(D, D),
            nn.Sigmoid())
        self.out = nn.Linear(D, D)

    def forward(self, P):                  # P: (B, T, J, 2)
        x = P.permute(0, 3, 1, 2)          # (B, 2, T, J)
        branches = []
        for c in self.convs:               # one atrous CBAM block per rate
            h = torch.relu(c(x))
            h = h * self.channel_att(h)[:, :, None, None]
            branches.append(h.mean(dim=(2, 3)))
        return self.out(torch.stack(branches).sum(0))  # branches are added


class GRUAttBranch(nn.Module):
    def __init__(self, d_in):
        super().__init__()
        self.rnn = Recurrent(d_in, D, cell="gru")
        self.att = TemporalAttention(D)

    def forward(self, x):
        return self.att(self.rnn(x))[0]


class TrouSPINet(nn.Module):
    def __init__(self, use_speed=True):
        super().__init__()
        self.use_speed = use_speed
        self.pseudo = AtrousBranch()
        self.jcd = GRUAttBranch(N_JOINTS * (N_JOINTS - 1) // 2)
        self.box = GRUAttBranch(4)
        if use_speed:
            self.speed = GRUAttBranch(1)
        self.fusion = ModalityAttention(D)
        self.dropout = nn.Dropout(0.5)
        self.g = SigmoidHead(D)

    def forward(self, P, B, S=None):
        u = [self.pseudo(P), self.jcd(joint_distances(P)), self.box(B)]
        if self.use_speed:
            u.append(self.speed(S))
        h, alpha = self.fusion(u)
        return self.g(self.dropout(h)), alpha


def loss_fn(model, y_hat, y, w_pos=1.0, w_neg=1.0, l2=0.001):
    """Class-weighted BCE (weights = inverse class frequencies) + L2."""
    w = torch.where(y > 0.5, torch.tensor(w_pos), torch.tensor(w_neg))
    bce = nn.functional.binary_cross_entropy(y_hat, y, weight=w)
    return bce + l2 * model.g.fc.weight.pow(2).sum()


if __name__ == "__main__":
    torch.manual_seed(0)
    n = 2
    P = torch.rand(n, T_OBS, N_JOINTS, 2)
    B = torch.randn(n, T_OBS, 4)
    S = torch.randn(n, T_OBS, 1)
    model = TrouSPINet()
    y_hat, alpha = model(P, B, S)
    loss_fn(model, y_hat, torch.ones(n)).backward()
    print(f"TrouSPI-Net : OK, output = {y_hat.detach().numpy().round(2)}, "
          f"modality weights = {alpha[0].detach().numpy().round(2)}")
