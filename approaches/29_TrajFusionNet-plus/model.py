"""
TrajFusionNet+ (Landry & Akhloufi, arXiv 2026, preprint) - illustrative
re-implementation.

NOT the official code. Official code: https://github.com/fglandry/TrajFusionNetPlus

Coding in the survey (Table 3):
    Modalities B, S, V, SG | psi Gen, G | Phi ovl (in); cat (ft, lt) | T SA | g sigma | L wCE | B

    psi : learned then frozen (modular training):
          - generative: Transformer encoder-decoder predicting the future
            trajectory and speed (60 steps)
          - 4 VAN networks (here: a small CNN stand-in)
          - structured: pedestrian-centred star graph (8 nodes from the
            SegFormer segmentation: pedestrians, vehicles, traffic lights...;
            nodes = coordinates, edges = distance and angle to the
            pedestrian) processed by the TokenGT graph Transformer at 4
            timesteps (t-15, t-10, t-5, t) ; here: a Transformer over the
            8 node tokens and 7 edge tokens
    Phi : - input level: observed and predicted boxes DRAWN on the scene
            images (4 instants)
          - feature level: the graph encodings (GAM) are concatenated to the
            sequence of the SAM branch
          - late level: dense layers fuse the SAM and VAM branches
    T   : self-attention over the past + predicted trajectory (15 + 60 = 75
          steps) ;
          temporal Transformer over the VAN encodings ; 16 observed frames
    g   : softmax
    L   : MSE (pre-training of the trajectory), then weighted cross-entropy
          (WCE), module by module
"""

import os
import sys

import torch
import torch.nn as nn

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from common.blocks import SmallCNN, TrajectoryPredictor, draw_boxes  # noqa: E402
from common.operators import (ConcatFusion, SelfAttentionEncoder,  # noqa: E402
                              SoftmaxHead)

T_SEQ, T_FUT, D, N_NODES, N_IMAGES = 15, 60, 64, 8, 4   # 15 past steps


class GraphEncoder(nn.Module):
    """Star graph around the pedestrian: node and edge tokens (TokenGT-like)."""

    def __init__(self):
        super().__init__()
        self.node = nn.Linear(2, D)        # node coordinates
        self.edge = nn.Linear(2, D)        # distance and angle to pedestrian
        self.type_id = nn.Embedding(2, D)  # 0 = node token, 1 = edge token
        self.enc = SelfAttentionEncoder(D, layers=2, heads=4)

    def forward(self, nodes):              # nodes: (B, N, 2), node 0 = pedestrian
        ped = nodes[:, 0]
        rel = nodes[:, 1:] - ped[:, None]  # 7 edges of the star graph
        edges = torch.stack([rel.norm(dim=-1),
                             torch.atan2(rel[..., 1], rel[..., 0])], -1)
        tok = torch.cat([self.node(nodes) + self.type_id.weight[0],
                         self.edge(edges) + self.type_id.weight[1]], dim=1)
        return self.enc(tok)               # (B, 15, D)


class TrajFusionNetPlus(nn.Module):
    def __init__(self):
        super().__init__()
        self.predictor = TrajectoryPredictor(5, T_SEQ, T_FUT)  # frozen later
        self.inp = nn.Linear(5, D)
        self.seq_type = nn.Embedding(2, D)
        self.graph = GraphEncoder()
        self.sam = SelfAttentionEncoder(D, layers=2, heads=4)
        self.vans = nn.ModuleList([SmallCNN(3, D) for _ in range(N_IMAGES)])
        self.vam = SelfAttentionEncoder(D, layers=1, heads=4)
        self.cat = ConcatFusion()
        self.dense = nn.Sequential(nn.Linear(2 * D, 80), nn.ReLU(),
                                   nn.Linear(80, 40), nn.ReLU())
        self.g = SoftmaxHead(40)

    def forward(self, B, S, images, nodes):
        past = torch.cat([B, S], dim=-1)
        with torch.no_grad():
            future = self.predictor(past)
        ids = torch.cat([torch.zeros(T_SEQ), torch.ones(T_FUT)]).long()
        seq = self.inp(torch.cat([past, future], 1)) + self.seq_type(ids)
        graphs = [self.graph(nodes[:, k]).mean(dim=1, keepdim=True)
                  for k in range(nodes.size(1))]        # one token per timestep
        seq = torch.cat([seq] + graphs, dim=1)          # Phi: cat (ft)
        u_sam = self.sam(seq).mean(dim=1)
        boxes = torch.cat([B, future[..., :4]], 1).clamp(0, 1)[:, ::8]
        v = torch.stack([van(draw_boxes(img, boxes))           # Phi: ovl (in)
                         for van, img in zip(self.vans, images)], dim=1)
        u_vam = self.vam(v).mean(dim=1)
        return self.g(self.dense(self.cat([u_sam, u_vam])))    # Phi: cat (lt)


def loss_fn(y_hat, y, w_pos=1.0, w_neg=1.0):
    w = torch.where(y > 0.5, torch.tensor(w_pos), torch.tensor(w_neg))
    return nn.functional.binary_cross_entropy(y_hat, y, weight=w)


if __name__ == "__main__":
    torch.manual_seed(0)
    n = 2
    B = torch.rand(n, T_SEQ, 4)
    S = torch.randn(n, T_SEQ, 1)
    images = [torch.rand(n, 3, 64, 64) for _ in range(N_IMAGES)]
    nodes = torch.rand(n, 4, N_NODES, 2)   # graphs at t-15, t-10, t-5, t
    model = TrajFusionNetPlus()
    y_hat = model(B, S, images, nodes)
    loss_fn(y_hat, torch.ones(n)).backward()
    print(f"TrajFusionNet+ : OK, output = {y_hat.detach().numpy().round(2)}")
