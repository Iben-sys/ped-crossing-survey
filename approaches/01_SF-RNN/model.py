"""
SF-RNN (Rasouli et al., BMVC 2019) - illustrative re-implementation.

NOT the official code. Official code: https://github.com/aras62/SF-GRU

Coding in the survey (Table 3):
    Modalities I, C, P, B, S | psi F | Phi hier (ft) | T RNN | g sigma | L CE | B

    psi : I, C -> frozen VGG16 (ImageNet) + global average pooling,
                  512 values per crop (here given as input features)
          P    -> OpenPose keypoints (18 x 2 = 36, normalised)
          B    -> box displacement relative to the first position (4)
          S    -> ego-vehicle speed (1)
    Phi : hierarchical fusion inside the recurrent stack,
          x_t^j = h_t^(j-1) (+) v_t^(j), bottom to top I -> C -> P -> B -> S
    T   : stacked recurrence, 5 GRUs (256 units), 15 frames (0.5 s)
    g   : linear layer on h^5 + sigmoid
    L   : binary cross-entropy, L2 = 1e-4
"""

import os
import sys

import torch
import torch.nn as nn

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from common.operators import Recurrent, SigmoidHead  # noqa: E402

T_OBS, D = 15, 256      # 15 frames (0.5 s) in the paper
DIMS = {"I": 512, "C": 512, "P": 36, "B": 4, "S": 1}
ORDER = ["I", "C", "P", "B", "S"]      # bottom to top of the stack


class SFRNN(nn.Module):
    def __init__(self):
        super().__init__()
        layers = []
        for j, m in enumerate(ORDER):
            d_in = DIMS[m] if j == 0 else D + DIMS[m]
            layers.append(Recurrent(d_in, D, cell="gru"))
        self.stack = nn.ModuleList(layers)
        self.g = SigmoidHead(D)

    def forward(self, x):                  # x: dict of (B, T, d_m)
        h = None
        for m, rnn in zip(ORDER, self.stack):
            inp = x[m] if h is None else torch.cat([h, x[m]], dim=-1)
            h = rnn(inp)                   # Phi: one more modality per level
        return self.g(h[:, -1])


def loss_fn(model, y_hat, y, l2=1e-4):
    bce = nn.functional.binary_cross_entropy(y_hat, y)
    return bce + l2 * sum(p.pow(2).sum() for p in model.parameters())


if __name__ == "__main__":
    torch.manual_seed(0)
    n = 2
    x = {m: torch.randn(n, T_OBS, d) for m, d in DIMS.items()}
    model = SFRNN()
    y_hat = model(x)
    loss_fn(model, y_hat, torch.ones(n)).backward()
    print(f"SF-RNN : OK, output = {y_hat.detach().numpy().round(2)}")
