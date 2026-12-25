"""
PIT (Zhou et al., IEEE T-ITS 2023) - illustrative re-implementation.

NOT the official code (no official code was found).

Coding in the survey (Table 3):
    Modalities I, B, P, S, V | psi L, F | Phi att (ft) | T PU | g sigma | L wCE | B

    psi : I -> ResNet-18 (pre-trained) + 1x1 conv + linear projection
               (here given as input features, 512 values per frame)
          B -> embedding ADDED to the appearance embedding
          P -> linear projection (TransPose, 17 keypoints)
          S -> learned lookup table + MLP (here: MLP on the speed value)
          V -> patches of the full frame + linear projection (ViT style)
    Phi : joint self-attention over the tokens [CLS; E_env; E_ped; E_veh]
          at each frame (one "Interaction Transformer Layer" per frame)
    T   : progressive update: 16 chained layers, one per frame ; the tokens
          of frame t-1 are fused with those of frame t by direct addition
    g   : MLP on the CLS token of the last frame
    L   : class-weighted cross-entropy (inverse frequencies)
"""

import os
import sys

import torch
import torch.nn as nn

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from common.operators import SigmoidHead  # noqa: E402

T_OBS, D, HEADS, N_PATCHES, D_PATCH = 16, 64, 4, 16, 16 * 16 * 3


class PIT(nn.Module):
    def __init__(self):
        super().__init__()
        self.app = nn.Linear(512, D)
        self.box = nn.Linear(4, D)
        self.pose = nn.Linear(17 * 2, D)
        self.veh = nn.Sequential(nn.Linear(1, D), nn.ReLU(), nn.Linear(D, D))
        self.env = nn.Linear(D_PATCH, D)
        self.cls = nn.Parameter(torch.zeros(1, 1, D))
        # one interaction layer per frame (progressive update)
        self.layers = nn.ModuleList([
            nn.TransformerEncoderLayer(D, HEADS, 2 * D, batch_first=True)
            for _ in range(T_OBS)])
        self.g = nn.Sequential(nn.Linear(D, D), nn.ReLU())
        self.head = SigmoidHead(D)

    def tokens(self, I, B, P, S, V, t):
        e_ped = (self.app(I[:, t]) + self.box(B[:, t])).unsqueeze(1)
        e_pose = self.pose(P[:, t]).unsqueeze(1)
        e_veh = self.veh(S[:, t]).unsqueeze(1)
        e_env = self.env(V[:, t])                       # (B, N_PATCHES, D)
        cls = self.cls.expand(I.size(0), -1, -1)
        return torch.cat([cls, e_env, e_ped, e_pose, e_veh], dim=1)

    def forward(self, I, B, P, S, V):
        z = None
        for t, layer in enumerate(self.layers):
            x = self.tokens(I, B, P, S, V, t)
            if z is not None:
                x = x + z                  # temporal fusion by addition
                x[:, 0] = z[:, 0]          # CLS of frame t-1 carried over
            z = layer(x)                   # Phi: joint self-attention
        return self.head(self.g(z[:, 0]))  # CLS token of the last frame


def loss_fn(y_hat, y, w_pos=1.0, w_neg=1.0):
    w = torch.where(y > 0.5, torch.tensor(w_pos), torch.tensor(w_neg))
    return nn.functional.binary_cross_entropy(y_hat, y, weight=w)


if __name__ == "__main__":
    torch.manual_seed(0)
    n = 2
    I = torch.randn(n, T_OBS, 512)
    B = torch.randn(n, T_OBS, 4)
    P = torch.randn(n, T_OBS, 34)
    S = torch.randn(n, T_OBS, 1)
    V = torch.randn(n, T_OBS, N_PATCHES, D_PATCH)
    model = PIT()
    y_hat = model(I, B, P, S, V)
    loss_fn(y_hat, torch.ones(n)).backward()
    print(f"PIT : OK, output = {y_hat.detach().numpy().round(2)}")
