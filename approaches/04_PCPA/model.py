"""
PCPA (Kotseruba et al., WACV 2021) - illustrative re-implementation.

NOT the official code. Official code:
https://github.com/ykotseruba/PedestrianActionBenchmark

Coding in the survey (Table 3):
    Modalities C, B, P, S | psi F | Phi att (lt) | T RNN, TC | g sigma | L CE | B

    psi : C  -> frozen C3D (here: a small 3D-conv stand-in, see README)
          B  -> box corners (4), raw
          P  -> OpenPose keypoints (18 x 2 = 36), raw
          S  -> ego-vehicle speed (1), raw (PIE only, omitted on JAAD)
    T   : GRU (256) + temporal attention for B, P, S ; 3D convolution for C
    Phi : modality attention AFTER T (late level), dropout 0.5
    g   : FC + sigmoid
    L   : binary cross-entropy, L2 = 0.001 on the final FC layer
"""

import os
import sys

import torch
import torch.nn as nn

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from common.operators import (ModalityAttention, Recurrent,  # noqa: E402
                              SigmoidHead, TemporalAttention)

T_OBS = 16      # observation window (frames)
D = 256         # GRU size reported in the paper


class KinematicBranch(nn.Module):
    """T for one kinematic modality: GRU + temporal attention."""

    def __init__(self, d_in):
        super().__init__()
        self.rnn = Recurrent(d_in, D, cell="gru")
        self.att = TemporalAttention(D)

    def forward(self, x):                  # x: (B, T, d_in)
        u, beta = self.att(self.rnn(x))    # u: (B, D)
        return u, beta


class ContextBranch(nn.Module):
    """psi + T for the local context C.

    In the paper: frozen C3D pre-trained on Sports-1M, flattened, then an FC
    layer with sigmoid to 256. Here a small 3D-conv stack stands in for C3D
    so that the file runs without the pre-trained weights.
    """

    def __init__(self):
        super().__init__()
        self.c3d_stand_in = nn.Sequential(
            nn.Conv3d(3, 16, 3, padding=1), nn.ReLU(), nn.MaxPool3d(2),
            nn.Conv3d(16, 32, 3, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool3d(1), nn.Flatten())
        self.fc = nn.Linear(32, D)

    def forward(self, clip):               # clip: (B, 3, T, H, W)
        return torch.sigmoid(self.fc(self.c3d_stand_in(clip)))


class PCPA(nn.Module):
    def __init__(self, use_speed=True):
        super().__init__()
        self.use_speed = use_speed         # False on JAAD
        self.box = KinematicBranch(4)
        self.pose = KinematicBranch(36)
        if use_speed:
            self.speed = KinematicBranch(1)
        self.context = ContextBranch()
        self.fusion = ModalityAttention(D)  # Phi at the late level
        self.dropout = nn.Dropout(0.5)
        self.g = SigmoidHead(D)

    def forward(self, C, B, P, S=None):
        u = [self.context(C), self.box(B)[0], self.pose(P)[0]]
        if self.use_speed:
            u.append(self.speed(S)[0])
        h, alpha = self.fusion(u)          # alpha: weight of each modality
        return self.g(self.dropout(h)), alpha


def loss_fn(model, y_hat, y, l2=0.001):
    """BCE + L2 on the final FC layer (weights of g only)."""
    bce = nn.functional.binary_cross_entropy(y_hat, y)
    return bce + l2 * model.g.fc.weight.pow(2).sum()


if __name__ == "__main__":
    torch.manual_seed(0)
    n = 2
    C = torch.randn(n, 3, T_OBS, 32, 32)   # small crops for the demo
    B = torch.randn(n, T_OBS, 4)
    P = torch.randn(n, T_OBS, 36)
    S = torch.randn(n, T_OBS, 1)
    model = PCPA(use_speed=True)
    y_hat, alpha = model(C, B, P, S)
    loss = loss_fn(model, y_hat, torch.ones(n))
    print(f"PCPA : OK, output = {y_hat.detach().numpy().round(2)}, "
          f"modality weights = {alpha[0].detach().numpy().round(2)}")
