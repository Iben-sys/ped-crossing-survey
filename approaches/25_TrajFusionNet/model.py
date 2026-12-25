"""
TrajFusionNet (Landry & Akhloufi, CMES 2026) - illustrative re-implementation.

NOT the official code. Official code: https://github.com/fglandry/TrajFusionNet

Coding in the survey (Table 3):
    Modalities B, S, V | psi Gen, F | Phi ovl (in); cat (lt) | T SA | g sigma | L wCE | B

    psi : learned then FROZEN (modular training, one group of layers at a
          time):
          - generative: non-autoregressive Transformer encoder-decoder that
            PREDICTS the future trajectory and speed (60 frames)
          - 2 VAN networks (large-kernel attention): the first on the first
            frame of the observation with the OBSERVED boxes drawn on it, the
            second on the last frame with the PREDICTED boxes drawn on it
            (here: a small CNN stand-in)
    Phi : - input level: the observed and predicted boxes are DRAWN on the
            scene images
          - late level: dense layers (80-40-2) fuse the SAM and VAM branches
          - inside SAM: concatenation past + future with sequence-type ids
    T   : self-attention (Transformer encoder) over 75 steps
          (15 past trajectory steps M_(t-14:t) + 60 predicted) ;
          16 observed frames (images I_(t-15) ... I_t)
    g   : softmax (2 classes)
    L   : MSE (pre-training of the trajectory and speed prediction), then
          BCE weighted by alpha (class imbalance), module by module
"""

import os
import sys

import torch
import torch.nn as nn

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from common.blocks import SmallCNN, TrajectoryPredictor, draw_boxes  # noqa: E402
from common.operators import (ConcatFusion, SelfAttentionEncoder,  # noqa: E402
                              SoftmaxHead)

T_SEQ, T_FUT, D = 15, 60, 64      # 15 past steps, 60 predicted


class SAM(nn.Module):
    """Sequence branch: observed + predicted trajectory and speed."""

    def __init__(self):
        super().__init__()
        self.inp = nn.Linear(5, D)          # box (4) + speed (1)
        self.type_id = nn.Embedding(2, D)   # 0 = observed, 1 = predicted
        self.enc = SelfAttentionEncoder(D, layers=2, heads=4)

    def forward(self, past, future):
        x = torch.cat([past, future], dim=1)           # (B, 75, 5)
        ids = torch.cat([torch.zeros(T_SEQ), torch.ones(T_FUT)]).long()
        h = self.enc(self.inp(x) + self.type_id(ids))
        return h.mean(dim=1)


class TrajFusionNet(nn.Module):
    def __init__(self):
        super().__init__()
        n_images = 2
        self.predictor = TrajectoryPredictor(5, T_SEQ, T_FUT)  # frozen later
        self.sam = SAM()
        self.vans = nn.ModuleList([SmallCNN(3, D) for _ in range(n_images)])
        self.cat = ConcatFusion()
        self.dense = nn.Sequential(nn.Linear(D * (1 + n_images), 80), nn.ReLU(),
                                   nn.Linear(80, 40), nn.ReLU())
        self.g = SoftmaxHead(40)

    def forward(self, B, S, images):
        past = torch.cat([B, S], dim=-1)
        with torch.no_grad():                          # frozen predictor
            future = self.predictor(past)
        u_sam = self.sam(past, future)
        # Phi_ovl: observed boxes on the first frame, predicted on the last
        first, last = images
        u_vam = [self.vans[0](draw_boxes(first, B.clamp(0, 1))),
                 self.vans[1](draw_boxes(last, future[..., :4].clamp(0, 1)[:, ::4]))]
        return self.g(self.dense(self.cat([u_sam] + u_vam)))


def loss_fn(y_hat, y, alpha=0.5):
    """BCE weighted by alpha for the class imbalance."""
    w = torch.where(y > 0.5, torch.tensor(alpha), torch.tensor(1 - alpha))
    return nn.functional.binary_cross_entropy(y_hat, y, weight=w)


if __name__ == "__main__":
    torch.manual_seed(0)
    n = 2
    B = torch.rand(n, T_SEQ, 4)
    S = torch.randn(n, T_SEQ, 1)
    images = [torch.rand(n, 3, 64, 64) for _ in range(2)]  # first, last
    model = TrajFusionNet()
    y_hat = model(B, S, images)
    loss_fn(y_hat, torch.ones(n)).backward()
    print(f"TrajFusionNet : OK, output = {y_hat.detach().numpy().round(2)}")
