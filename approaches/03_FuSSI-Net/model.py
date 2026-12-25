"""
FuSSI-Net (Piccoli et al., Asilomar 2020) - illustrative re-implementation.

NOT the official code (no official code was found).

Coding in the survey (Table 3):
    Modalities I, P | psi L, E | Phi ovl (in) | T TC | g sigma | L CE | B

    Phi : early fusion in pixel space: the skeleton is drawn on the
          pedestrian crop BEFORE psi (input level). The paper compares
          early, late and combined fusion; early fusion is the best and is
          the one coded in the survey.
    psi : spatio-temporal 3D DenseNet learned on the target data
          (here: a small 3D-conv stand-in)
    T   : 3D convolutions over 16 frames (inside the DenseNet)
    g   : two probabilities (crossing / not crossing)
    L   : negative log-likelihood
"""

import os
import sys

import torch
import torch.nn as nn

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from common.blocks import SmallCNN3D, draw_keypoints  # noqa: E402
from common.operators import SoftmaxHead  # noqa: E402

T_OBS, D, N_JOINTS = 16, 64, 9      # 17 keypoints detected, 9 kept


class FuSSINet(nn.Module):
    def __init__(self):
        super().__init__()
        self.psi_T = SmallCNN3D(3, D)  # stand-in for the 3D DenseNet
        self.g = SoftmaxHead(D)

    @staticmethod
    def overlay(I, P):
        """Phi_ovl: draw the skeleton of each frame on its crop."""
        frames = [draw_keypoints(I[:, :, t], P[:, t]) for t in range(I.size(2))]
        return torch.stack(frames, dim=2)

    def forward(self, I, P):           # I: (B, 3, T, H, W), P: (B, T, J, 2)
        return self.g(self.psi_T(self.overlay(I, P)))


def loss_fn(y_hat, y):
    """Negative log-likelihood of the two classes."""
    return nn.functional.binary_cross_entropy(y_hat, y)


if __name__ == "__main__":
    torch.manual_seed(0)
    n = 2
    I = torch.rand(n, 3, T_OBS, 32, 32)
    P = torch.rand(n, T_OBS, N_JOINTS, 2)
    model = FuSSINet()
    y_hat = model(I, P)
    loss_fn(y_hat, torch.ones(n)).backward()
    print(f"FuSSI-Net : OK, output = {y_hat.detach().numpy().round(2)}")
