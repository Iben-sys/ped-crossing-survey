"""
Shared building blocks of the unified formulation used in the survey

    y_hat = g( T( Phi( psi(x) ) ) ),   trained with  L + lambda * Omega

Illustrative code written for the survey. It is NOT the official code of any
approach. Each block is kept short so that it can be read next to the paper.

Shapes: B = batch size, T = number of frames, d = feature size.
"""

import math
import torch
import torch.nn as nn


# =====================================================================
# Phi : fusion operators (Eqs. 3-7 of the survey)
# =====================================================================

class ConcatFusion(nn.Module):
    """Phi_concat : [z1 ; ... ; zM] along the feature dimension."""

    def forward(self, zs):
        return torch.cat(zs, dim=-1)


class ModalityAttention(nn.Module):
    """Phi_att : sum_m alpha_m z^m, alpha = softmax(s(z^1, ..., z^M)).

    One scalar weight per modality and per sample. The score function is
    s(z^m) = v^T tanh(W z^m). All modalities must have the same size d.
    Returns the fused vector and the weights alpha (B, M).
    """

    def __init__(self, d):
        super().__init__()
        self.W = nn.Linear(d, d)
        self.v = nn.Linear(d, 1, bias=False)

    def forward(self, zs):
        z = torch.stack(zs, dim=1)                        # (B, M, d)
        scores = self.v(torch.tanh(self.W(z))).squeeze(-1)  # (B, M)
        alpha = torch.softmax(scores, dim=1)
        fused = (alpha.unsqueeze(-1) * z).sum(dim=1)      # (B, d)
        return fused, alpha


class GateFusion(nn.Module):
    """Phi_gate : z1 * sigmoid(f(z2)).

    f is a learned linear projection, or None for a parameter-free gate.
    """

    def __init__(self, d_in=None, d_out=None):
        super().__init__()
        self.f = nn.Linear(d_in, d_out) if d_in is not None else None

    def forward(self, z1, z2):
        g = self.f(z2) if self.f is not None else z2
        return z1 * torch.sigmoid(g)


class ProductFusion(nn.Module):
    """Phi_prod : z1 * z2 * ... * zM (element-wise, no parameters)."""

    def forward(self, zs):
        out = zs[0]
        for z in zs[1:]:
            out = out * z
        return out


class CrossAttention(nn.Module):
    """Phi_cross : softmax(Q(z1) K(z2)^T / sqrt(d)) V(z2).

    Queries come from z1, keys and values from z2. Inputs are token
    sequences (B, n, d).
    """

    def __init__(self, d, heads=1):
        super().__init__()
        self.att = nn.MultiheadAttention(d, heads, batch_first=True)

    def forward(self, z1, z2):
        out, _ = self.att(query=z1, key=z2, value=z2)
        return out


# =====================================================================
# T : temporal operators
# =====================================================================

class Recurrent(nn.Module):
    """GRU or LSTM over (B, T, d_in). Returns the full sequence (B, T, d)."""

    def __init__(self, d_in, d, cell="gru"):
        super().__init__()
        rnn = nn.GRU if cell == "gru" else nn.LSTM
        self.rnn = rnn(d_in, d, batch_first=True)

    def forward(self, x):
        out, _ = self.rnn(x)
        return out


class TemporalAttention(nn.Module):
    """Attention over the frames of a recurrent sequence.

    The last hidden state is the query: score(h_T, h_s) = h_T^T W h_s.
    The context vector is combined with h_T: u = tanh(W_c [c ; h_T]).
    Returns u (B, d) and the frame weights (B, T).
    """

    def __init__(self, d):
        super().__init__()
        self.W = nn.Linear(d, d, bias=False)
        self.Wc = nn.Linear(2 * d, d, bias=False)

    def forward(self, h):
        h_last = h[:, -1]                                     # (B, d)
        scores = torch.bmm(self.W(h), h_last.unsqueeze(-1)).squeeze(-1)
        beta = torch.softmax(scores, dim=1)                  # (B, T)
        c = (beta.unsqueeze(-1) * h).sum(dim=1)
        u = torch.tanh(self.Wc(torch.cat([c, h_last], dim=-1)))
        return u, beta


class TemporalConv(nn.Module):
    """1D temporal convolution over (B, T, d_in) -> (B, T, d)."""

    def __init__(self, d_in, d, k=3):
        super().__init__()
        self.conv = nn.Conv1d(d_in, d, k, padding=k // 2)

    def forward(self, x):
        return torch.relu(self.conv(x.transpose(1, 2))).transpose(1, 2)


class PositionalEncoding(nn.Module):
    """Sinusoidal positional encoding added to (B, T, d)."""

    def __init__(self, d, max_len=512):
        super().__init__()
        pe = torch.zeros(max_len, d)
        pos = torch.arange(max_len).unsqueeze(1)
        div = torch.exp(torch.arange(0, d, 2) * (-math.log(10000.0) / d))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe)

    def forward(self, x):
        return x + self.pe[: x.size(1)]


class SelfAttentionEncoder(nn.Module):
    """Transformer encoder (self-attention over the frames), (B, T, d)."""

    def __init__(self, d, layers, heads, dropout=0.1):
        super().__init__()
        self.pos = PositionalEncoding(d)
        layer = nn.TransformerEncoderLayer(d, heads, 2 * d, dropout,
                                           batch_first=True)
        self.enc = nn.TransformerEncoder(layer, layers)

    def forward(self, x):
        return self.enc(self.pos(x))


# =====================================================================
# g : decision operators
# =====================================================================

class SigmoidHead(nn.Module):
    """g = sigmoid(w^T u + b): one crossing probability per sample."""

    def __init__(self, d):
        super().__init__()
        self.fc = nn.Linear(d, 1)

    def forward(self, u):
        return torch.sigmoid(self.fc(u)).squeeze(-1)


class SoftmaxHead(nn.Module):
    """g = softmax over two classes (not crossing, crossing).

    Returns the probability of the class "crossing".
    """

    def __init__(self, d, hidden=None):
        super().__init__()
        if hidden is None:
            self.net = nn.Linear(d, 2)
        else:
            self.net = nn.Sequential(nn.Linear(d, hidden), nn.ReLU(),
                                     nn.Linear(hidden, 2))

    def forward(self, u):
        return torch.softmax(self.net(u), dim=-1)[..., 1]
