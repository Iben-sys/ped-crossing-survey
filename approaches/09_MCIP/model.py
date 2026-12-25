"""
MCIP (Ham, Bae & Moon, ECCV Workshops 2022) - illustrative re-implementation.

NOT the official code (no official code was found).

Coding in the survey (Table 3):
    Modalities I, Seg, P, B, S | psi F | Phi cat, att (lt) | T RNN | g sigma | L n.r. | P

    psi : I local (crop x2) -> frozen VGG16 (ImageNet)
          global context    -> DeepLabV3 segmentation (Cityscapes)
          (both given here as input features, 512 values per frame)
          P, B, S raw
    T   : one GRU (256) per stream (Multi-Stream Encoding) + temporal
          attention ; 15 observed frames
    Phi : concatenation (integration unit) of the visual and non-visual
          modules, then a final attention (late level)
    g   : FC + sigmoid
    L   : loss not reported ; L2 1e-3, dropout 0.5 after the attention
          (a BCE is used below as a placeholder)
"""

import os
import sys

import torch
import torch.nn as nn

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from common.operators import (ConcatFusion, ModalityAttention,  # noqa: E402
                              Recurrent, SigmoidHead, TemporalAttention)

T_OBS, D = 15, 256
DIMS = {"I": 512, "Seg": 512, "P": 36, "B": 4, "S": 1}


class Stream(nn.Module):
    def __init__(self, d_in):
        super().__init__()
        self.rnn = Recurrent(d_in, D)
        self.att = TemporalAttention(D)

    def forward(self, x):
        return self.att(self.rnn(x))[0]


class MCIP(nn.Module):
    def __init__(self):
        super().__init__()
        self.streams = nn.ModuleDict({m: Stream(d) for m, d in DIMS.items()})
        self.cat = ConcatFusion()
        self.visual = nn.Linear(2 * D, D)
        self.nonvisual = nn.Linear(3 * D, D)
        self.att = ModalityAttention(D)
        self.dropout = nn.Dropout(0.5)
        self.g = SigmoidHead(D)

    def forward(self, x):
        u = {m: s(x[m]) for m, s in self.streams.items()}
        v = self.visual(self.cat([u["I"], u["Seg"]]))
        nv = self.nonvisual(self.cat([u["P"], u["B"], u["S"]]))
        fused, alpha = self.att([v, nv])
        return self.g(self.dropout(fused))


def loss_fn(y_hat, y):
    """Placeholder: the loss is not reported in the paper."""
    return nn.functional.binary_cross_entropy(y_hat, y)


if __name__ == "__main__":
    torch.manual_seed(0)
    n = 2
    x = {m: torch.randn(n, T_OBS, d) for m, d in DIMS.items()}
    model = MCIP()
    y_hat = model(x)
    loss_fn(y_hat, torch.ones(n)).backward()
    print(f"MCIP : OK, output = {y_hat.detach().numpy().round(2)}")
