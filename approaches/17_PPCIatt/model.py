"""
PPCIatt (Alofi et al., IEEE IV 2024) - illustrative re-implementation.

NOT the official code. Official code:
https://github.com/afnan29alofi/Pedestrian-Intent-Prediction

Coding in the survey (Table 3):
    Modalities P, B, S | psi F | Phi hier (ft); att, cat (lt) | T RNN | g sigma | L CE | B

    psi : P -> re-estimated with HRNet (frozen) on the crops, normalised
               coordinates (instead of the OpenPose keypoints of the benchmark)
          B, S -> raw coordinates
    Phi : hybrid with two concatenated branches
          (1) hierarchical: P -> (+) B -> (+) S in 3 successive LSTMs,
              then attention (feature level)
          (2) one attention per modality, outputs concatenated (late level)
    T   : LSTM (256 units) + temporal attention (Luong score h_t^T W_s h_s) ;
          16 frames
    g   : FC + sigmoid
    L   : BCE, Adam
"""

import os
import sys

import torch
import torch.nn as nn

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from common.operators import (ConcatFusion, Recurrent,  # noqa: E402
                              SigmoidHead, TemporalAttention)

T_OBS, D = 16, 256
DIMS = {"P": 34, "B": 4, "S": 1}          # HRNet: 17 keypoints x 2


class LSTMAtt(nn.Module):
    def __init__(self, d_in):
        super().__init__()
        self.rnn = Recurrent(d_in, D, cell="lstm")
        self.att = TemporalAttention(D)

    def forward(self, x):
        return self.att(self.rnn(x))[0]


class PPCIatt(nn.Module):
    def __init__(self):
        super().__init__()
        # branch 1: hierarchical
        self.h_p = Recurrent(DIMS["P"], D, cell="lstm")
        self.h_pb = Recurrent(D + DIMS["B"], D, cell="lstm")
        self.h_pbs = Recurrent(D + DIMS["S"], D, cell="lstm")
        self.h_att = TemporalAttention(D)
        # branch 2: one attention per modality
        self.per_mod = nn.ModuleDict({m: LSTMAtt(d) for m, d in DIMS.items()})
        self.cat = ConcatFusion()
        self.g = SigmoidHead(4 * D)

    def forward(self, P, B, S):
        h = self.h_p(P)
        h = self.h_pb(torch.cat([h, B], -1))
        u_hier = self.h_att(self.h_pbs(torch.cat([h, S], -1)))[0]
        u_mod = [self.per_mod[m](x) for m, x in zip(DIMS, (P, B, S))]
        return self.g(self.cat([u_hier] + u_mod))


if __name__ == "__main__":
    torch.manual_seed(0)
    n = 2
    P = torch.randn(n, T_OBS, 34)
    B = torch.randn(n, T_OBS, 4)
    S = torch.randn(n, T_OBS, 1)
    model = PPCIatt()
    y_hat = model(P, B, S)
    nn.functional.binary_cross_entropy(y_hat, torch.ones(n)).backward()
    print(f"PPCIatt : OK, output = {y_hat.detach().numpy().round(2)}")
