"""
Faster-PCPNet (Yang et al., IEEE T-TE 2024) - illustrative re-implementation.

NOT the official code. The link given in the paper
(https://github.com/zjrcczu/Faster-PCPNet) is currently inactive.

Coding in the survey (Table 3):
    Modalities P, B, S | psi G, E | Phi prod (lt) | T TC, RNN | g sigma | L CE | B

    psi : P  -> graph convolution on the skeleton (TCGC in the paper,
                here simplified to a learned adjacency, see README)
          E  -> explicit triple quasi-polar coordinates: cos theta of the
                box centre with respect to 3 poles at the bottom of the image,
                O1 = (0, 1080), O2 = (960, 1080), O3 = (1920, 1080),
                as relative variations over time
          B  -> box centre ; S -> ego-vehicle speed
    T   : temporal convolution (kernel 3x1) in the graph branch,
          1D convolution (kernel 3) for S and the quasi-polar coordinates,
          1D convolution + GRU (64) for the box
    Phi : element-wise product of the 4 globally pooled vectors
          F = Pool(F_K) * Pool(F_S) * Pool(F_P) * Pool(F_C)   (no parameters)
    g   : MLP + softmax (2 classes)
    L   : cross-entropy
"""

import os
import sys

import torch
import torch.nn as nn

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from common.operators import (ProductFusion, Recurrent,  # noqa: E402
                              SoftmaxHead, TemporalConv)

T_OBS = 16
N_JOINTS = 17   # keypoints, each (x, y, confidence)
D = 64          # common feature size (the product needs equal sizes)


def quasi_polar(centre, poles):
    """Explicit psi: triple quasi-polar coordinates of the box centre.

    centre: (B, T, 2) box centre in pixels ; poles: the 3 poles O1, O2, O3.
    The polar axis is horizontal, so cos theta = dx / distance.
    Returns (B, T, 3): cos theta for each pole, as variations relative to
    the first frame (the exact form of the variation is given in the paper).
    """
    feats = []
    for (px, py) in poles:
        dx = centre[..., 0] - px
        dy = centre[..., 1] - py
        feats.append(dx / (torch.sqrt(dx ** 2 + dy ** 2) + 1e-6))
    f = torch.stack(feats, dim=-1)
    return f - f[:, :1]                    # relative variation


class SkeletonGraphBranch(nn.Module):
    """Graph convolution on the skeleton + temporal convolution (3x1)."""

    def __init__(self):
        super().__init__()
        self.A = nn.Parameter(torch.eye(N_JOINTS))      # learned adjacency
        self.spatial = nn.Linear(3, D)
        self.temporal = nn.Conv2d(D, D, (3, 1), padding=(1, 0))

    def forward(self, P):                  # P: (B, T, J, 3)
        x = torch.einsum("ij,btjc->btic", torch.softmax(self.A, -1), P)
        x = torch.relu(self.spatial(x))    # (B, T, J, D)
        x = torch.relu(self.temporal(x.permute(0, 3, 1, 2)))  # (B, D, T, J)
        return x.mean(dim=(2, 3))          # global pooling -> (B, D)


class FasterPCPNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.pose = SkeletonGraphBranch()
        self.speed = TemporalConv(1, D, k=3)
        self.polar = TemporalConv(3, D, k=3)
        self.box_conv = TemporalConv(2, D, k=3)
        self.box_gru = Recurrent(D, D, cell="gru")
        self.fusion = ProductFusion()      # parameter-free
        self.g = SoftmaxHead(D, hidden=D)

    def forward(self, P, B_centre, S, poles):
        f_k = self.pose(P)
        f_s = self.speed(S).mean(dim=1)
        f_c = self.polar(quasi_polar(B_centre, poles)).mean(dim=1)
        f_p = self.box_gru(self.box_conv(B_centre)).mean(dim=1)
        h = self.fusion([f_k, f_s, f_p, f_c])
        return self.g(h)


def loss_fn(y_hat, y):
    """Cross-entropy on the two classes (written on p(crossing))."""
    return nn.functional.binary_cross_entropy(y_hat, y)


if __name__ == "__main__":
    torch.manual_seed(0)
    n = 2
    P = torch.randn(n, T_OBS, N_JOINTS, 3)
    B_centre = torch.rand(n, T_OBS, 2) * torch.tensor([1920.0, 1080.0])
    S = torch.randn(n, T_OBS, 1)
    poles = [(0.0, 1080.0), (960.0, 1080.0), (1920.0, 1080.0)]  # O1, O2, O3
    model = FasterPCPNet()
    y_hat = model(P, B_centre, S, poles)
    loss = loss_fn(y_hat, torch.ones(n))
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Faster-PCPNet : OK, output = {y_hat.detach().numpy().round(2)}, "
          f"parameters of this sketch = {n_params}")
