"""
Gated-S2R-PCP (Bai et al., IEEE T-ITS 2025) - illustrative re-implementation.

NOT the official code. The official repository
(https://github.com/JWFanggit/Gated-S2R-PCP) currently contains only a README.

Coding in the survey (Table 3):
    Modalities B, I | psi F, L | Phi att (ft) | T SA, RNN | g sigma | L CE, dist | B+

    At test time: B and I (crop 1.5x, 112 x 112). At training time only:
    synthetic CARLA data (B, RGB, depth, semantics).

    psi : B -> student (ResNet-18 + LSTM(100)) distilled from a Transformer
               teacher (3 layers, 8 heads) trained on synthetic boxes
          I -> TimeSformer backbone (16 x 16 patches), shared between real
               images, style-transferred images (AdaIN) and synthetic
               depth / semantics (here: frame features given as input)
    Phi : learnable gated unit (LGU) over F = [f_S(B_real); f_psi(I_st); f_psi(I_real)]
          (distilled boxes, style-transferred images, real images):
          w = Norm(LL(F)), w in R^(1x3), LL = 3 linear layers ;
          f_gate = w (+) F, where (+) is the weighted summation of F by w
    T   : spatio-temporal attention (patch backbone) ; LSTM (student) ;
          16 frames
    g   : 3 linear layers + Gumbel-softmax
    L   : BCE + distillation + style + domain-adversarial terms
          (the transfer losses play the role of Omega)
"""

import os
import sys

import torch
import torch.nn as nn

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from common.operators import ConcatFusion, SelfAttentionEncoder  # noqa: E402

T_OBS, D, D_IMG = 16, 100, 256


class Teacher(nn.Module):
    """Transformer teacher on boxes (training only, synthetic data)."""

    def __init__(self):
        super().__init__()
        self.inp = nn.Linear(4, 96)
        self.enc = SelfAttentionEncoder(96, layers=3, heads=8)
        self.out = nn.Linear(96, D)

    def forward(self, B):
        return self.out(self.enc(self.inp(B)).mean(1))


class GatedS2R(nn.Module):
    def __init__(self):
        super().__init__()
        self.student = nn.LSTM(4, D, batch_first=True)   # box student
        self.img = SelfAttentionEncoder(D_IMG, layers=2, heads=8)
        self.img_proj = nn.Linear(D_IMG, D)    # f_psi -> size of f_S
        self.cat = ConcatFusion()
        self.LL = nn.Sequential(nn.Linear(3 * D, D), nn.ReLU(),   # 3 linear
                                nn.Linear(D, D), nn.ReLU(),       # layers
                                nn.Linear(D, 3))
        self.g = nn.Sequential(nn.Linear(D, D), nn.ReLU(),
                               nn.Linear(D, D), nn.ReLU(), nn.Linear(D, 2))

    def forward(self, B, I_st, I_real, tau=1.0):
        f_box = self.student(B)[0][:, -1]
        f_st = self.img_proj(self.img(I_st).mean(dim=1))      # shared backbone
        f_real = self.img_proj(self.img(I_real).mean(dim=1))
        F = torch.stack([f_box, f_st, f_real], dim=1)          # (B, 3, D)
        w = torch.softmax(self.LL(self.cat([f_box, f_st, f_real])), dim=-1)
        f_gate = (w.unsqueeze(-1) * F).sum(dim=1)              # weighted sum
        logits = self.g(f_gate)
        p = nn.functional.gumbel_softmax(logits, tau=tau, hard=False)[:, 1]
        return p, f_box


def distillation_loss(f_student, f_teacher):
    """Feature distillation term (one of the transfer losses)."""
    return nn.functional.mse_loss(f_student, f_teacher.detach())


if __name__ == "__main__":
    torch.manual_seed(0)
    n = 2
    B = torch.randn(n, T_OBS, 4)
    I_real = torch.randn(n, T_OBS, D_IMG)    # real frames (features)
    I_st = torch.randn(n, T_OBS, D_IMG)      # style-transferred frames
    model, teacher = GatedS2R(), Teacher()
    p, f_box = model(B, I_st, I_real)
    loss = (nn.functional.binary_cross_entropy(p.clamp(1e-6, 1 - 1e-6),
                                               torch.ones(n))
            + distillation_loss(f_box, teacher(B)))
    loss.backward()
    print(f"Gated-S2R-PCP : OK, output = {p.detach().numpy().round(2)}")
