"""
Crossing or Not? (Yang B. et al., IEEE T-ITS 2022) - illustrative re-implementation.

NOT the official code (no official code was found).

Coding in the survey (Table 3):
    Modalities I, B, S, C | psi F, E | Phi cat (lt) | T TC | g sigma | L foc | P

    psi : I  -> pre-trained ResNet3D-34 (Kinetics) on three crops
                (upper body, lower body, whole body) ; here a 3D-conv stand-in
          E  -> explicit pedestrian-vehicle distances (x_dis, y_dis) computed
                from the box (given here as input)
          S, C -> reduced to hand-set prior weights:
                w_v depends on the vehicle state ;
                w_b = 5 if a crosswalk, stop or pedestrian sign is detected
                (Faster R-CNN), otherwise 1
    T   : 3D convolutions over 16 frames
    Phi : late fusion  f_a (+) (w_v * w_b * y_dis)
          (best variant: the weighted y_dis is concatenated directly)
    g   : FC with 2 outputs
    L   : focal loss (alpha = 0.5, gamma = 2), weight decay 5e-4, SGD
"""

import os
import sys

import torch
import torch.nn as nn

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from common.blocks import SmallCNN3D  # noqa: E402
from common.operators import ConcatFusion, SoftmaxHead  # noqa: E402

T_OBS, D = 16, 64


class CrossingOrNot(nn.Module):
    def __init__(self):
        super().__init__()
        # one stand-in per crop (upper, lower, whole body)
        self.crops = nn.ModuleList([SmallCNN3D(3, D) for _ in range(3)])
        self.cat = ConcatFusion()
        self.g = SoftmaxHead(3 * D + 1)

    def forward(self, crops, y_dis, w_v, w_b):
        f_a = self.cat([net(c) for net, c in zip(self.crops, crops)])
        prior = (w_v * w_b * y_dis).unsqueeze(-1)   # hand-set weights
        return self.g(self.cat([f_a, prior]))


def focal_loss(p, y, alpha=0.5, gamma=2.0):
    p_t = torch.where(y > 0.5, p, 1 - p)
    a_t = torch.where(y > 0.5, torch.tensor(alpha), torch.tensor(1 - alpha))
    return (-a_t * (1 - p_t) ** gamma * torch.log(p_t + 1e-8)).mean()


if __name__ == "__main__":
    torch.manual_seed(0)
    n = 2
    crops = [torch.rand(n, 3, T_OBS, 32, 32) for _ in range(3)]
    y_dis = torch.rand(n)                 # distance at the last frame
    w_v = torch.tensor([1.0, 1.0])        # placeholder vehicle-state weights
    w_b = torch.tensor([5.0, 1.0])        # 5: crosswalk/sign detected, else 1
    model = CrossingOrNot()
    y_hat = model(crops, y_dis, w_v, w_b)
    focal_loss(y_hat, torch.ones(n)).backward()
    print(f"Crossing or Not? : OK, output = {y_hat.detach().numpy().round(2)}")
