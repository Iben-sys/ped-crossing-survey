"""
SingleRNN (Kotseruba et al., IEEE IV 2020) - illustrative re-implementation.

NOT the official code. Implementation by the same authors in the benchmark:
https://github.com/ykotseruba/PedestrianActionBenchmark

Coding in the survey (Table 3):
    Modalities B, S, C, Int | psi F | Phi cat (ft); cat (lt) | T RNN | g sigma | L CE | B

    psi : B normalised, S raw
          C   -> frozen VGG16 (ImageNet) + global average pooling
                 (here given as input features, 512 values per frame)
          Int -> scalar intention probability annotated by humans (oracle)
    Phi : early concatenation of B, S, C at each frame (feature level)
          + late concatenation of Int after T (late level)
    T   : GRU (256 units), 15 frames (0.5 s) in the original paper
    g   : fully connected layer + sigmoid (activation not specified)
    L   : cross-entropy (action), Adam

    The benchmark re-implementation used for the results of the survey
    drops Int and adds I and P (see Table 3, footnote).
"""

import os
import sys

import torch
import torch.nn as nn

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from common.operators import ConcatFusion, Recurrent, SigmoidHead  # noqa: E402

T_OBS, D = 15, 256


class SingleRNN(nn.Module):
    def __init__(self, d_b=4, d_s=1, d_c=512):
        super().__init__()
        self.early = ConcatFusion()        # Phi, feature level
        self.rnn = Recurrent(d_b + d_s + d_c, D, cell="gru")
        self.late = ConcatFusion()         # Phi, late level
        self.g = SigmoidHead(D + 1)

    def forward(self, B, S, C, Int):
        h = self.rnn(self.early([B, S, C]))[:, -1]   # last GRU state
        return self.g(self.late([h, Int]))


def loss_fn(y_hat, y):
    return nn.functional.binary_cross_entropy(y_hat, y)


if __name__ == "__main__":
    torch.manual_seed(0)
    n = 2
    B = torch.randn(n, T_OBS, 4)
    S = torch.randn(n, T_OBS, 1)
    C = torch.randn(n, T_OBS, 512)
    Int = torch.rand(n, 1)
    model = SingleRNN()
    y_hat = model(B, S, C, Int)
    loss_fn(y_hat, torch.ones(n)).backward()
    print(f"SingleRNN : OK, output = {y_hat.detach().numpy().round(2)}")
