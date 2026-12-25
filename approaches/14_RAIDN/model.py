"""
RAIDN (Yang B. et al., IEEE T-ITS 2024) - illustrative re-implementation.

NOT the official code. The link given in the paper
(https://github.com/wrysmile99/RAIG) is currently inactive.

Coding in the survey (Table 3):
    Modalities P, O, A | psi G, Gen | Phi gate (ft) | T SA, TC | g sigma | L CE, con | B+

    psi : P -> Multi-Scale Graph Transformer (GCN with spatial
               self-attention, learned topology), completed by 30 PREDICTED
               future poses (MLP, generative)
          O, A -> pedestrian-centred graph of the 4 nearest traffic objects:
               position embeddings + word embeddings of the ANNOTATED
               attributes, relational interaction GCN
          No ego-vehicle speed.
    Phi : multiplicative gate  U = S_A * sigmoid(GAP(S_I))
          (the interaction modulates the action), then channel attention
          + residual connection
    T   : MS-TTL: 4 parallel temporal branches at different scales
          (self-attention + temporal convolution) ; 16 frames
    g   : linear (dropout 0.25)
    L   : BCE + eta (L_CL(F_T) + L_CL(F_S)), contrastive loss pulling the
          features toward the class centres (crossing / not crossing),
          eta = 0.1
"""

import os
import sys

import torch
import torch.nn as nn

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from common.blocks import GraphConv  # noqa: E402
from common.operators import GateFusion, SigmoidHead  # noqa: E402

T_OBS, T_FUT, N_JOINTS, N_OBJ, D, VOCAB = 16, 30, 17, 4, 64, 50


class PoseBranch(nn.Module):
    """Generative psi (future poses) + graph with spatial self-attention."""

    def __init__(self):
        super().__init__()
        self.future = nn.Linear(T_OBS, T_FUT)          # MLP over time
        self.gc = GraphConv(N_JOINTS, 3, D)            # (x, y, depth)
        self.spatial_att = nn.MultiheadAttention(D, 4, batch_first=True)

    def forward(self, P):                              # (B, T, J, 3)
        fut = self.future(P.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        x = self.gc(torch.cat([P, fut], dim=1))        # (B, T', J, D)
        b, t, j, d = x.shape
        x = x.reshape(b * t, j, d)
        x, _ = self.spatial_att(x, x, x)
        return x.mean(dim=1).view(b, t, d)             # (B, T', D)


class InteractionBranch(nn.Module):
    """Pedestrian-centred graph of the nearest objects with attributes."""

    def __init__(self):
        super().__init__()
        self.pos = nn.Linear(4, D)
        self.word = nn.Embedding(VOCAB, D)
        star = torch.zeros(N_OBJ + 1, N_OBJ + 1)
        star[0, :] = star[:, 0] = 1.0                  # pedestrian at centre
        self.gc = GraphConv(N_OBJ + 1, D, D, A0=star + torch.eye(N_OBJ + 1))

    def forward(self, O, A):          # O: (B, T, N+1, 4), A: (B, T, N+1) ids
        return self.gc(self.pos(O) + self.word(A)).mean(dim=2)  # (B, T, D)


class MultiScaleTemporal(nn.Module):
    """4 parallel temporal branches (self-attention + temporal conv)."""

    def __init__(self):
        super().__init__()
        self.convs = nn.ModuleList([nn.Conv1d(D, D, 3, padding=r, dilation=r)
                                    for r in (1, 2, 3, 4)])
        self.att = nn.MultiheadAttention(D, 4, batch_first=True)

    def forward(self, x):                              # (B, T, D)
        a, _ = self.att(x, x, x)
        outs = [torch.relu(c(a.transpose(1, 2))) for c in self.convs]
        return torch.stack(outs).mean(0).mean(-1)      # (B, D)


class RAIDN(nn.Module):
    def __init__(self):
        super().__init__()
        self.action = PoseBranch()
        self.interaction = InteractionBranch()
        self.gate = GateFusion()                       # sigmoid(GAP(S_I))
        self.channel_att = nn.Sequential(nn.Linear(D, D), nn.Sigmoid())
        self.T = MultiScaleTemporal()
        self.dropout = nn.Dropout(0.25)
        self.g = SigmoidHead(D)

    def forward(self, P, O, A):
        S_A = self.action(P)                           # (B, T', D)
        S_I = self.interaction(O, A).mean(dim=1, keepdim=True)  # GAP
        U = self.gate(S_A, S_I)                        # Phi: gate
        U = U * self.channel_att(U) + S_A              # channel att + residual
        F_T = self.T(U)
        return self.g(self.dropout(F_T)), F_T


class CenterContrast(nn.Module):
    """Contrastive term pulling features toward their class centre."""

    def __init__(self):
        super().__init__()
        self.centres = nn.Parameter(torch.randn(2, D))

    def forward(self, f, y):
        return (f - self.centres[y.long()]).pow(2).sum(-1).mean()


if __name__ == "__main__":
    torch.manual_seed(0)
    n = 2
    P = torch.randn(n, T_OBS, N_JOINTS, 3)
    O = torch.randn(n, T_OBS, N_OBJ + 1, 4)
    A = torch.randint(0, VOCAB, (n, T_OBS, N_OBJ + 1))
    model, contrast = RAIDN(), CenterContrast()
    y = torch.ones(n)
    y_hat, F_T = model(P, O, A)
    loss = nn.functional.binary_cross_entropy(y_hat, y) + 0.1 * contrast(F_T, y)
    loss.backward()
    print(f"RAIDN : OK, output = {y_hat.detach().numpy().round(2)}")
