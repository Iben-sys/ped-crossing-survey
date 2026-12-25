"""
Pedestrian Graph+ (Cadena et al., IEEE T-ITS 2022) - illustrative re-implementation.

NOT the official code. Official code:
https://github.com/RodrigoGantier/Pedestrian_graph_plus

Coding in the survey (Table 3):
    Modalities P, I, Seg, S | psi G, Gen, F | Phi gate (ft) | T TC | g sigma | L wCE | B+

    psi : P   -> 19 keypoints (x, y, z, score), GCN with a learned adaptive
                 adjacency matrix (AAM),
                 completed by 30 PREDICTED future poses (generative)
          I + Seg -> local crop and DeepLabV3 segmentation of the LAST frame
                 only, 2D convolution module
          S   -> 1D convolution module
    Phi : multiplicative gate of Squeeze-and-Excitation type: the secondary
          branches (I + Seg, S) are squeezed, passed through a sigmoid and
          weight the channels of the main GCN
    T   : temporal convolutions (kernel 5 x 1) in 2 GC layers ; observation
          window of 32 frames
    g   : GAP + channel attention (SE) + FC with 3 sigmoid outputs
          (not crossing, crossing, "irrelevant"); at test time the
          "irrelevant" class is added to "not crossing"
    L   : class-weighted BCE on the 3 outputs, dropout 0.75
"""

import os
import sys

import torch
import torch.nn as nn

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from common.blocks import SmallCNN, STGCNBlock  # noqa: E402
from common.operators import GateFusion, TemporalConv  # noqa: E402

T_OBS, T_FUT, N_JOINTS, D = 32, 30, 19, 64


class FuturePosePredictor(nn.Module):
    """Generative psi: predicts 30 future poses from the observed ones
    (a GCN in the paper; here a linear map over time, see README)."""

    def __init__(self):
        super().__init__()
        self.time_map = nn.Linear(T_OBS, T_FUT)

    def forward(self, P):                  # (B, T_obs, J, 4)
        return self.time_map(P.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)


class PedestrianGraphPlus(nn.Module):
    def __init__(self):
        super().__init__()
        self.future = FuturePosePredictor()
        self.gc1 = STGCNBlock(N_JOINTS, 4, D, kt=5)  # node = (x, y, z, score)
        self.gc2 = STGCNBlock(N_JOINTS, D, D, kt=5)
        self.img = SmallCNN(4, D)          # crop (3) + segmentation (1)
        self.speed = TemporalConv(1, D, k=3)
        self.gate_img = GateFusion(D, D)
        self.gate_speed = GateFusion(D, D)
        self.se = nn.Sequential(nn.Linear(D, D), nn.Sigmoid())
        self.dropout = nn.Dropout(0.75)
        self.fc = nn.Linear(D, 3)

    def forward(self, P, I_seg, S):
        P_all = torch.cat([P, self.future(P)], dim=1)   # observed + predicted
        h = self.gc2(self.gc1(P_all)).mean(dim=(1, 2))  # GAP -> (B, D)
        h = self.gate_img(h, self.img(I_seg))           # Phi: SE-type gates
        h = self.gate_speed(h, self.speed(S).mean(dim=1))
        h = h * self.se(h)                              # channel attention
        p = torch.sigmoid(self.fc(self.dropout(h)))     # (NC, C, irrelevant)
        return p

    @staticmethod
    def crossing_probability(p):
        """Test time: 'irrelevant' is added to 'not crossing'."""
        nc = p[:, 0] + p[:, 2]
        return p[:, 1] / (p[:, 1] + nc)


def loss_fn(p, y3, w=None):
    """Class-weighted BCE on the 3 outputs. y3: one-hot (B, 3)."""
    return nn.functional.binary_cross_entropy(p, y3, weight=w)


if __name__ == "__main__":
    torch.manual_seed(0)
    n = 2
    P = torch.rand(n, T_OBS, N_JOINTS, 4)
    I_seg = torch.rand(n, 4, 64, 64)       # last frame only
    S = torch.randn(n, T_OBS, 1)
    model = PedestrianGraphPlus()
    p = model(P, I_seg, S)
    loss_fn(p, torch.tensor([[0., 1., 0.], [1., 0., 0.]])).backward()
    y_hat = model.crossing_probability(p)
    print(f"Pedestrian Graph+ : OK, output = {y_hat.detach().numpy().round(2)}")
