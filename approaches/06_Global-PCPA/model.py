"""
Global PCPA (Yang D. et al., IEEE T-IV 2022) - illustrative re-implementation.

NOT the official code. Official code:
https://github.com/OSU-Haolin/Pedestrian_Crossing_Intention_Prediction

Coding in the survey (Table 3):
    Modalities C, Seg, B, P, S | psi F | Phi hier (ft); cat, att (lt) | T RNN | g sigma | L CE | B+

    psi : C local  -> frozen VGG19 (ImageNet), features [16, 512]
          C global -> semantic masks from DeepLabV3 (Cityscapes), important
                      objects kept, target pedestrian masked
          (both given here as input features, 512 values per frame)
          P (36), B, S raw
    Phi : non-visual branch hierarchical (P -> (+) B -> (+) S, one GRU per
          level, feature level); visual branch: local and global in parallel,
          concatenated; then concatenation visual / non-visual + attention
          block (late level)
    T   : GRU (256) + temporal attention in each branch
    g   : FC + sigmoid
    L   : BCE, L2 = 0.001 on the FC layer, dropout 0.5 in the attention
"""

import os
import sys

import torch
import torch.nn as nn

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from common.operators import (ConcatFusion, ModalityAttention,  # noqa: E402
                              Recurrent, SigmoidHead, TemporalAttention)

T_OBS, D = 16, 256


class GRUAtt(nn.Module):
    def __init__(self, d_in):
        super().__init__()
        self.rnn = Recurrent(d_in, D)
        self.att = TemporalAttention(D)

    def forward(self, x, return_seq=False):
        h = self.rnn(x)
        return h if return_seq else self.att(h)[0]


class GlobalPCPA(nn.Module):
    def __init__(self):
        super().__init__()
        # non-visual hierarchical branch
        self.gru_p = GRUAtt(36)
        self.gru_pb = GRUAtt(D + 4)
        self.gru_pbs = GRUAtt(D + 1)
        # visual branch
        self.local = GRUAtt(512)
        self.glob = GRUAtt(512)
        self.cat = ConcatFusion()
        self.visual_proj = nn.Linear(2 * D, D)
        self.att = ModalityAttention(D)
        self.dropout = nn.Dropout(0.5)
        self.g = SigmoidHead(D)

    def forward(self, C_local, C_global, B, P, S):
        h = self.gru_p(P, return_seq=True)
        h = self.gru_pb(torch.cat([h, B], -1), return_seq=True)
        u_nonvis = self.gru_pbs(torch.cat([h, S], -1))
        u_vis = self.visual_proj(self.cat([self.local(C_local),
                                           self.glob(C_global)]))
        fused, alpha = self.att([u_vis, u_nonvis])
        return self.g(self.dropout(fused)), alpha


def loss_fn(model, y_hat, y, l2=0.001):
    bce = nn.functional.binary_cross_entropy(y_hat, y)
    return bce + l2 * model.g.fc.weight.pow(2).sum()


if __name__ == "__main__":
    torch.manual_seed(0)
    n = 2
    C_local = torch.randn(n, T_OBS, 512)
    C_global = torch.randn(n, T_OBS, 512)
    B = torch.randn(n, T_OBS, 4)
    P = torch.randn(n, T_OBS, 36)
    S = torch.randn(n, T_OBS, 1)
    model = GlobalPCPA()
    y_hat, alpha = model(C_local, C_global, B, P, S)
    loss_fn(model, y_hat, torch.ones(n)).backward()
    print(f"Global PCPA : OK, output = {y_hat.detach().numpy().round(2)}, "
          f"weights (visual, non-visual) = {alpha[0].detach().numpy().round(2)}")
