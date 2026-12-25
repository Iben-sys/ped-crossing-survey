"""
CIPF (Ham et al., CVPRW 2023) - illustrative re-implementation.

NOT the official code (no official code was found).

Coding in the survey (Table 3):
    Modalities P, B, S, C, Seg, V | psi F | Phi hier (ft); cat, att (lt) | T RNN, TC | g sigma | L n.r. | P

    8 inputs: P (OpenPose), B, S ; local context (1.5x), global context
    (DeepLabV3 segmentation), scene (whole image) ; local box and local
    environment (pedestrian masked in grey).

    psi : contexts -> frozen VGG19 (ImageNet) + max pooling
          (given here as input features, 512 values per frame)
          local box and local environment -> C3D (here a 3D-conv stand-in)
    Phi : three modules
          - observational: hierarchical stacking P -> (+) B -> (+) S in GRUs
            (as in SF-RNN, feature level)
          - contextual: 3 GRUs concatenated, then attention
          - convolutional: C3D features concatenated
          final fusion of the 3 module outputs (late level)
    T   : GRU (256) + temporal attention ; 3D convolutions ; 15 frames
    g   : FC + sigmoid
    L   : loss not reported ; L2 1e-4 on the last FC layer, dropout 0.5
          (a BCE is used below as a placeholder)
"""

import os
import sys

import torch
import torch.nn as nn

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from common.blocks import SmallCNN3D  # noqa: E402
from common.operators import (ConcatFusion, ModalityAttention,  # noqa: E402
                              Recurrent, SigmoidHead, TemporalAttention)

T_OBS, D = 15, 256


class CIPF(nn.Module):
    def __init__(self):
        super().__init__()
        # observational module (hierarchical)
        self.gru_p = Recurrent(36, D)
        self.gru_pb = Recurrent(D + 4, D)
        self.gru_pbs = Recurrent(D + 1, D)
        self.att_obs = TemporalAttention(D)
        # contextual module
        self.ctx = nn.ModuleList([Recurrent(512, D) for _ in range(3)])
        self.ctx_proj = nn.Linear(3 * D, D)
        self.att_ctx = TemporalAttention(D)
        # convolutional module
        self.c3d_box = SmallCNN3D(3, D)
        self.c3d_env = SmallCNN3D(3, D)
        self.conv_proj = nn.Linear(2 * D, D)
        # final fusion
        self.cat = ConcatFusion()
        self.att = ModalityAttention(D)
        self.dropout = nn.Dropout(0.5)
        self.g = SigmoidHead(D)

    def forward(self, P, B, S, contexts, box_clip, env_clip):
        h = self.gru_p(P)
        h = self.gru_pb(torch.cat([h, B], -1))
        u_obs = self.att_obs(self.gru_pbs(torch.cat([h, S], -1)))[0]
        hc = self.cat([rnn(c) for rnn, c in zip(self.ctx, contexts)])
        u_ctx = self.att_ctx(self.ctx_proj(hc))[0]
        u_conv = self.conv_proj(self.cat([self.c3d_box(box_clip),
                                          self.c3d_env(env_clip)]))
        fused, alpha = self.att([u_obs, u_ctx, u_conv])
        return self.g(self.dropout(fused))


def loss_fn(y_hat, y):
    """Placeholder: the loss is not reported in the paper."""
    return nn.functional.binary_cross_entropy(y_hat, y)


if __name__ == "__main__":
    torch.manual_seed(0)
    n = 2
    P = torch.randn(n, T_OBS, 36)
    B = torch.randn(n, T_OBS, 4)
    S = torch.randn(n, T_OBS, 1)
    contexts = [torch.randn(n, T_OBS, 512) for _ in range(3)]
    box_clip = torch.rand(n, 3, T_OBS, 32, 32)
    env_clip = torch.rand(n, 3, T_OBS, 32, 32)
    model = CIPF()
    y_hat = model(P, B, S, contexts, box_clip, env_clip)
    loss_fn(y_hat, torch.ones(n)).backward()
    print(f"CIPF : OK, output = {y_hat.detach().numpy().round(2)}")
