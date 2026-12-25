"""
ODM (Liu et al., IEEE T-ITS 2026) - illustrative re-implementation.

NOT the official code (no official code was found).

Coding in the survey (Table 3):
    Modalities B, S | psi Gen | Phi gate (ft) | T SA, RNN | g sigma | L MT | P

    psi : learned GENERATIVE: diffusion model (K = 100 steps) whose denoising
          network is a Transformer masked by the occlusion (deformable
          attention and adaptive normalisation in the paper) ; it
          RECONSTRUCTS the occluded steps, guided by the occlusion mask in
          the reverse process ; GRU encoder per modality
    Phi : multiplicative gate (adaptive selection of the features of each
          modality, instead of a concatenation) ; here the gate is computed
          from the concatenation of all modalities
    T   : denoising Transformer (2 encoder / decoder layers, 8 heads) ; GRU ;
          intention Transformer (4 layers, 4 heads) ; 15 observed frames
    g   : intention Transformer + binary classifier
    L   : multi-task  L_diff (MSE on the noise, reconstruction)
          + lambda L_CE (intention), lambda = 1.2
"""

import os
import sys

import torch
import torch.nn as nn

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from common.operators import SelfAttentionEncoder, SigmoidHead  # noqa: E402

T_OBS, K_STEPS, D, D_IN = 15, 100, 64, 7   # box corners + centre (6) + speed


class Denoiser(nn.Module):
    """Predicts the noise, conditioned on the step and the occlusion mask."""

    def __init__(self):
        super().__init__()
        self.inp = nn.Linear(2 * D_IN + 1, D)   # x_k, observed x * mask, mask
        self.step = nn.Embedding(K_STEPS, D)
        self.enc = SelfAttentionEncoder(D, layers=2, heads=8)
        self.out = nn.Linear(D, D_IN)

    def forward(self, x_k, x_obs, mask, k):
        h = self.inp(torch.cat([x_k, x_obs * mask, mask], -1))
        return self.out(self.enc(h + self.step(k)[:, None]))


class Diffusion(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = Denoiser()
        betas = torch.linspace(1e-4, 0.02, K_STEPS)
        self.register_buffer("betas", betas)
        self.register_buffer("abar", torch.cumprod(1 - betas, 0))

    def loss(self, x0, mask):
        k = torch.randint(0, K_STEPS, (x0.size(0),))
        eps = torch.randn_like(x0)
        a = self.abar[k][:, None, None]
        x_k = a.sqrt() * x0 + (1 - a).sqrt() * eps
        return nn.functional.mse_loss(self.net(x_k, x0, mask, k), eps)

    @torch.no_grad()
    def reconstruct(self, x_obs, mask):
        """Reverse process; observed steps are kept, occluded ones filled."""
        x = torch.randn_like(x_obs)
        for k in reversed(range(K_STEPS)):
            kk = torch.full((x.size(0),), k, dtype=torch.long)
            eps = self.net(x, x_obs, mask, kk)
            b, a = self.betas[k], self.abar[k]
            x = (x - b / (1 - a).sqrt() * eps) / (1 - b).sqrt()
            if k > 0:
                x = x + b.sqrt() * torch.randn_like(x)
            x = mask * x_obs + (1 - mask) * x
        return x


class ODM(nn.Module):
    def __init__(self):
        super().__init__()
        self.diffusion = Diffusion()
        self.gru_b = nn.GRU(6, D, batch_first=True)
        self.gru_s = nn.GRU(1, D, batch_first=True)
        self.gate = nn.Linear(2 * D, 2 * D)
        self.T = SelfAttentionEncoder(2 * D, layers=4, heads=4)
        self.g = SigmoidHead(2 * D)

    def forward(self, x_obs, mask):
        x = self.diffusion.reconstruct(x_obs, mask)
        z = torch.cat([self.gru_b(x[..., :6])[0], self.gru_s(x[..., 6:])[0]], -1)
        h = z * torch.sigmoid(self.gate(z))      # Phi: gate
        return self.g(self.T(h)[:, -1])


if __name__ == "__main__":
    torch.manual_seed(0)
    n = 2
    x_obs = torch.randn(n, T_OBS, D_IN)
    mask = (torch.rand(n, T_OBS, 1) > 0.3).float()   # 0 = occluded step
    model = ODM()
    y_hat = model(x_obs, mask)
    loss = (model.diffusion.loss(x_obs, mask)
            + 1.2 * nn.functional.binary_cross_entropy(y_hat, torch.ones(n)))
    loss.backward()
    print(f"ODM : OK, output = {y_hat.detach().numpy().round(2)}")
