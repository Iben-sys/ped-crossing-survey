"""
PedAST-GCN (Ling et al., IEEE T-ITS 2024) - illustrative re-implementation.

NOT the official code (no official code was found).

Coding in the survey (Table 3):
    Modalities P, B, S | psi G | Phi att (lt) | T TC | g sigma | L CE | B

    psi : one graph per modality, each processed by its own ST-GCN stream
          with learned edge weights
          - skeleton (18 joints, natural connections)
          - box (directed graph with 4 vertices)
          - speed (directed graph: vehicle as a particle + virtual point at
            the centre of the box)
    T   : temporal convolutions (kernel K_t x 1) in 3 STA-GCN units, with
          temporal attention ; 32 frames in the paper, 16 kept in the survey
    Phi : pooling (GAP for the pose, temporal pooling for B and S),
          then modality attention with score s_f (s_e W_a)^T,
          the box serving as reference
    g   : dropout + FC
    L   : BCE (PIE, JAAD_beh), weight decay 5e-4
"""

import os
import sys

import torch
import torch.nn as nn

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from common.blocks import STGCNBlock  # noqa: E402
from common.operators import SigmoidHead  # noqa: E402

T_OBS, D, KT = 16, 64, 9
NODES = {"P": 18, "B": 4, "S": 2}


class Stream(nn.Module):
    """3 ST-GCN units with temporal attention."""

    def __init__(self, n_nodes):
        super().__init__()
        self.units = nn.Sequential(STGCNBlock(n_nodes, 2, D, KT),
                                   STGCNBlock(n_nodes, D, D, KT),
                                   STGCNBlock(n_nodes, D, D, KT))
        self.t_att = nn.Linear(D, 1)

    def forward(self, x):                  # (B, T, N, 2)
        h = self.units(x).mean(dim=2)      # pool over nodes -> (B, T, D)
        w = torch.softmax(self.t_att(h), dim=1)
        return (w * h).sum(dim=1)          # temporal attention pooling


class PedASTGCN(nn.Module):
    def __init__(self):
        super().__init__()
        self.streams = nn.ModuleDict({m: Stream(n) for m, n in NODES.items()})
        self.W_a = nn.Linear(D, D, bias=False)
        self.dropout = nn.Dropout(0.5)
        self.g = SigmoidHead(D)

    def forward(self, x):
        f = {m: s(x[m]) for m, s in self.streams.items()}
        F = torch.stack([f["P"], f["B"], f["S"]], dim=1)     # (B, 3, D)
        ref = self.W_a(f["B"]).unsqueeze(-1)                 # box reference
        alpha = torch.softmax(torch.bmm(F, ref).squeeze(-1), dim=1)
        h = (alpha.unsqueeze(-1) * F).sum(dim=1)
        return self.g(self.dropout(h)), alpha


if __name__ == "__main__":
    torch.manual_seed(0)
    n = 2
    x = {m: torch.randn(n, T_OBS, k, 2) for m, k in NODES.items()}
    model = PedASTGCN()
    y_hat, alpha = model(x)
    nn.functional.binary_cross_entropy(y_hat, torch.ones(n)).backward()
    print(f"PedAST-GCN : OK, output = {y_hat.detach().numpy().round(2)}, "
          f"weights (P, B, S) = {alpha[0].detach().numpy().round(2)}")
