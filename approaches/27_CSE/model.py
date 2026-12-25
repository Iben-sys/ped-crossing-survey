"""
CSE (Chiang et al., Scientific Reports 2026) - illustrative re-implementation.

NOT the official code (code announced in the paper but not found).

Coding in the survey (Table 3):
    Modalities P, B, A | psi G, L | Phi stack (dc) | T RNN, TC | g meta | L n.r. | P

    psi : three independent streams, each trained separately
          - M1: GCN + GRU (16) on the skeleton (configuration of Pedestrian
                Graph)
          - M2: stacked GRUs on the ANNOTATED categorical attributes of JAAD
          - M3: shallow 1D CNN on the trajectory (position, depth
                approximated by the box size, speed)
          No image.
    Phi : stacking: the outputs S1, S2, S3 of the base models, obtained
          out-of-fold (5 stratified folds), are concatenated and passed to a
          meta-classifier (decision level)
    T   : recurrence (GRU in M1 and M2) ; temporal convolution (M3) ;
          segments of 32 frames (16 in Table 3 of the paper)
    g   : meta-classifier (type not specified in the text) + sigmoid
    L   : loss not reported (a BCE is used here as a placeholder)
"""

import os
import sys

import torch
import torch.nn as nn

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from common.blocks import GraphConv  # noqa: E402
from common.operators import ConcatFusion, SigmoidHead  # noqa: E402

T_OBS, N_JOINTS, N_ATTR, VOCAB = 16, 17, 9, 10


class M1Skeleton(nn.Module):
    def __init__(self):
        super().__init__()
        self.gc = GraphConv(N_JOINTS, 2, 16)
        self.gru = nn.GRU(16, 16, batch_first=True)
        self.out = SigmoidHead(16)

    def forward(self, P):                  # (B, T, J, 2)
        h = self.gc(P).mean(dim=2)
        return self.out(self.gru(h)[0][:, -1])


class M2Attributes(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(VOCAB, 8)
        self.gru = nn.GRU(8 * N_ATTR, 32, num_layers=2, batch_first=True)
        self.out = SigmoidHead(32)

    def forward(self, A):                  # (B, T, N_ATTR) category ids
        return self.out(self.gru(self.emb(A).flatten(2))[0][:, -1])


class M3Trajectory(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Sequential(nn.Conv1d(4, 16, 3, padding=1), nn.ReLU(),
                                  nn.AdaptiveAvgPool1d(1), nn.Flatten())
        self.out = SigmoidHead(16)

    def forward(self, traj):               # (B, T, 4): x, y, box size, speed
        return self.out(self.conv(traj.transpose(1, 2)))


class CSE(nn.Module):
    def __init__(self):
        super().__init__()
        self.bases = nn.ModuleList([M1Skeleton(), M2Attributes(), M3Trajectory()])
        self.cat = ConcatFusion()
        self.meta = nn.Linear(3, 1)        # placeholder meta-classifier

    def base_outputs(self, P, A, traj):
        """In training, these must be out-of-fold predictions (5 folds)."""
        return [m(x).unsqueeze(-1) for m, x in zip(self.bases, (P, A, traj))]

    def forward(self, P, A, traj):
        S = self.cat(self.base_outputs(P, A, traj))   # Phi: stacking
        return torch.sigmoid(self.meta(S)).squeeze(-1)


if __name__ == "__main__":
    torch.manual_seed(0)
    n = 2
    P = torch.randn(n, T_OBS, N_JOINTS, 2)
    A = torch.randint(0, VOCAB, (n, T_OBS, N_ATTR))
    traj = torch.randn(n, T_OBS, 4)
    model = CSE()
    y_hat = model(P, A, traj)
    nn.functional.binary_cross_entropy(y_hat, torch.ones(n)).backward()
    print(f"CSE : OK, output = {y_hat.detach().numpy().round(2)}")
