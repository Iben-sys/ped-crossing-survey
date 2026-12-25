"""
PTINet (Munir & Kucner, Transportation Research Part C 2025) - illustrative
re-implementation.

NOT the official code. Official code: https://github.com/munirfarzeen/PTINet

Coding in the survey (Table 3):
    Modalities B, V, OF, A | psi L, F | Phi cat (lt) | T RNN | g multi | L MT, KL | P

    psi : V  -> learned convolutional LSTM (3 cells, 5 x 5 kernels, 32 filters)
          OF -> ResNet-50 on RAFT optical flow (here: features given as input)
          B (position + velocity) and time-varying ANNOTATED attributes ->
                LSTM-VAE (2 layers of 512, Gaussian latent of size 64)
          fixed attributes -> MLP (64)
    Phi : concatenation of the module outputs (late level)
    T   : recurrence (C-LSTM, LSTM-VAE) ; iterative LSTM decoders over the
          future horizon ; 16 observed frames
    g   : LSTM intention decoder (one output per future step)
          + LSTM trajectory decoder
    L   : lambda_traj (beta * D_KL + RMSE) + lambda_int * BCE ;
          the KL term plays the role of Omega
"""

import os
import sys

import torch
import torch.nn as nn

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from common.operators import ConcatFusion  # noqa: E402

T_OBS, T_FUT, D_LAT, D = 16, 15, 64, 64
D_VAR, D_FIX, D_OF = 6, 8, 256


class ConvLSTMCell(nn.Module):
    def __init__(self, c_in, c_hid=32, k=5):
        super().__init__()
        self.c_hid = c_hid
        self.conv = nn.Conv2d(c_in + c_hid, 4 * c_hid, k, padding=k // 2)

    def forward(self, x, state):
        h, c = state
        i, f, o, g = self.conv(torch.cat([x, h], 1)).chunk(4, 1)
        c = torch.sigmoid(f) * c + torch.sigmoid(i) * torch.tanh(g)
        h = torch.sigmoid(o) * torch.tanh(c)
        return h, c


class SceneCLSTM(nn.Module):
    """3 stacked ConvLSTM cells over the full frames."""

    def __init__(self):
        super().__init__()
        self.cells = nn.ModuleList([ConvLSTMCell(3), ConvLSTMCell(32),
                                    ConvLSTMCell(32)])
        self.out = nn.Linear(32, D)

    def forward(self, V):                  # (B, T, 3, H, W)
        n, _, _, H, W = V.shape
        states = [(V.new_zeros(n, 32, H, W),) * 2 for _ in self.cells]
        for t in range(V.size(1)):
            x = V[:, t]
            for k, cell in enumerate(self.cells):
                states[k] = cell(x, states[k])
                x = states[k][0]
        return self.out(x.mean(dim=(2, 3)))


class LSTMVAE(nn.Module):
    """Encoder of the box and time-varying attributes (Gaussian latent)."""

    def __init__(self, d_in):
        super().__init__()
        self.lstm = nn.LSTM(d_in, 512, num_layers=2, batch_first=True)
        self.mu = nn.Linear(512, D_LAT)
        self.logvar = nn.Linear(512, D_LAT)

    def forward(self, x):
        h = self.lstm(x)[0][:, -1]
        mu, logvar = self.mu(h), self.logvar(h)
        z = mu + torch.randn_like(mu) * (0.5 * logvar).exp()
        kl = -0.5 * (1 + logvar - mu ** 2 - logvar.exp()).sum(-1).mean()
        return z, kl


class PTINet(nn.Module):
    def __init__(self):
        super().__init__()
        self.scene = SceneCLSTM()
        self.flow = nn.Linear(D_OF, D)
        self.vae = LSTMVAE(4 + D_VAR)
        self.fixed = nn.Sequential(nn.Linear(D_FIX, 64), nn.ReLU())
        self.cat = ConcatFusion()
        d_h = D + D + D_LAT + 64
        self.int_dec = nn.LSTM(d_h, D, batch_first=True)
        self.int_out = nn.Linear(D, 1)
        self.traj_dec = nn.LSTM(d_h, D, batch_first=True)
        self.traj_out = nn.Linear(D, 4)

    def forward(self, B, V, OF, A_var, A_fix):
        z, kl = self.vae(torch.cat([B, A_var], -1))
        h = self.cat([self.scene(V), self.flow(OF.mean(1)), z,
                      self.fixed(A_fix)])
        h_rep = h.unsqueeze(1).expand(-1, T_FUT, -1)
        p_int = torch.sigmoid(self.int_out(self.int_dec(h_rep)[0])).squeeze(-1)
        traj = self.traj_out(self.traj_dec(h_rep)[0])
        return p_int, traj, kl


def loss_fn(p_int, y, traj, traj_gt, kl, beta=1.0, l_traj=1.0, l_int=1.0):
    rmse = torch.sqrt(nn.functional.mse_loss(traj, traj_gt))
    bce = nn.functional.binary_cross_entropy(p_int, y.unsqueeze(1).expand_as(p_int))
    return l_traj * (beta * kl + rmse) + l_int * bce


if __name__ == "__main__":
    torch.manual_seed(0)
    n = 2
    B = torch.randn(n, T_OBS, 4)
    V = torch.rand(n, T_OBS, 3, 24, 42)    # small frames for the demo
    OF = torch.randn(n, T_OBS, D_OF)
    A_var = torch.randn(n, T_OBS, D_VAR)
    A_fix = torch.randn(n, D_FIX)
    model = PTINet()
    p_int, traj, kl = model(B, V, OF, A_var, A_fix)
    loss_fn(p_int, torch.ones(n), traj, torch.randn_like(traj), kl).backward()
    print(f"PTINet : OK, output (first future step) = "
          f"{p_int[:, 0].detach().numpy().round(2)}")
