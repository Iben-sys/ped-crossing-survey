"""
ADAPT (Rahman et al., arXiv 2026, preprint) - illustrative re-implementation.

NOT the official code. Official code: https://github.com/imamahasane/ADAPT

Coding in the survey (Table 3):
    Modalities I, D, Seg, B, P, S | psi F, L | Phi cross, gate, top-k (ft) | T SSM, SA | g sigma | L wCE | B+

    psi : pre-trained, PARTIALLY frozen: Swin-V2-T shared between the 4 visual
          modalities (local RGB, global and local depth, global semantics),
          patch embedding and first 2 stages frozen, upper stages unfrozen in
          3 steps (here: a small CNN stand-in) ; Mamba (selective SSM,
          2 layers) for the motion (B, P, S)
    Phi : - Cross-Modality Guided Attention (CMGA): hierarchical
            channel-spatial attention fusing the LOCAL visual streams (RGB,
            depth) and the GLOBAL ones (depth, semantics), through a
            learnable adaptive routing gate
          - Sparse Cross-Modal Attention (SCMA): between the visual and the
            motion representations, only the top-k attention paths (k = 2)
            are kept ; the selection mask is kept for interpretability
    T   : selective SSM (Mamba) + ViT-like Transformer (TFF)
    g   : MLP + sigmoid
    L   : class-weighted BCE (w_c = M / 2 n_c) + mu * sum ||W||_F^2
          (L2 on the head, mu = 1e-3) ; the sparsity is structural (in Phi),
          not in Omega
"""

import os
import sys

import torch
import torch.nn as nn

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from common.blocks import SmallCNN  # noqa: E402
from common.operators import SelfAttentionEncoder, SigmoidHead  # noqa: E402

T_OBS, D, TOP_K = 16, 64, 2
LOCAL, GLOBAL = ["I", "D_local"], ["D_global", "Seg"]
VISUAL = LOCAL + GLOBAL


class SelectiveSSM(nn.Module):
    """Minimal selective state-space layer (Mamba-like, sequential scan).

    Input-dependent step size Delta and matrices B, C ; diagonal A.
    """

    def __init__(self, d, n_state=8):
        super().__init__()
        self.A_log = nn.Parameter(torch.zeros(d, n_state))
        self.to_delta = nn.Linear(d, d)
        self.to_B = nn.Linear(d, n_state)
        self.to_C = nn.Linear(d, n_state)

    def forward(self, x):                  # (B, T, d)
        A = -torch.exp(self.A_log)         # (d, N), negative for stability
        delta = nn.functional.softplus(self.to_delta(x))
        Bm, Cm = self.to_B(x), self.to_C(x)
        h = x.new_zeros(x.size(0), x.size(2), A.size(1))
        ys = []
        for t in range(x.size(1)):
            dA = torch.exp(delta[:, t, :, None] * A)
            h = dA * h + delta[:, t, :, None] * Bm[:, t, None] * x[:, t, :, None]
            ys.append((h * Cm[:, t, None]).sum(-1))
        return torch.stack(ys, dim=1) + x


class TopKCrossAttention(nn.Module):
    """Cross-attention between modality tokens, keeping the k best pairs."""

    def __init__(self, d, k):
        super().__init__()
        self.k = k
        self.q, self.kk, self.v = (nn.Linear(d, d) for _ in range(3))

    def forward(self, z):                  # (B, M, d) one token per modality
        s = self.q(z) @ self.kk(z).transpose(1, 2) / z.size(-1) ** 0.5
        top = s.topk(self.k, dim=-1).indices
        mask = torch.zeros_like(s, dtype=torch.bool).scatter(-1, top, True)
        att = torch.softmax(s.masked_fill(~mask, float("-inf")), dim=-1)
        return att @ self.v(z), mask


class ADAPT(nn.Module):
    def __init__(self):
        super().__init__()
        self.swin_stand_in = SmallCNN(3, D)            # shared backbone
        self.motion_in = nn.ModuleDict({"B": nn.Linear(4, D),
                                        "P": nn.Linear(36, D),
                                        "S": nn.Linear(1, D)})
        self.mamba = nn.Sequential(SelectiveSSM(D), SelectiveSSM(D))
        self.guided = nn.MultiheadAttention(D, 4, batch_first=True)  # CMGA
        self.route = nn.Linear(2 * D, 1)               # adaptive routing gate
        self.topk = TopKCrossAttention(D, TOP_K)
        self.tff = SelfAttentionEncoder(D, layers=2, heads=4)
        self.g = nn.Sequential(nn.Linear(D, D), nn.ReLU())
        self.head = SigmoidHead(D)

    def forward(self, visual, motion):
        # visual: dict of (B, 3, H, W) ; motion: dict of (B, T, d)
        loc = torch.stack([self.swin_stand_in(visual[m]) for m in LOCAL], 1)
        glo = torch.stack([self.swin_stand_in(visual[m]) for m in GLOBAL], 1)
        loc = loc + self.guided(loc, glo, glo)[0]     # CMGA: local <- global
        glo = glo + self.guided(glo, loc, loc)[0]     # CMGA: global <- local
        r = torch.sigmoid(self.route(torch.cat([loc.mean(1), glo.mean(1)], -1)))
        vis_tok = torch.cat([r[:, None] * loc, (1 - r[:, None]) * glo], 1)
        mo = [self.mamba(self.motion_in[m](motion[m])) for m in "BPS"]
        mo_tok = torch.stack([x[:, -1] for x in mo], dim=1)          # (B, 3, D)
        tokens = torch.cat([vis_tok, mo_tok], dim=1)                 # (B, 7, D)
        fused, mask = self.topk(tokens)                              # SCMA
        h = self.tff(fused).mean(dim=1)
        return self.head(self.g(h)), mask


def loss_fn(model, y_hat, y, w_pos=1.0, w_neg=1.0, mu=1e-3):
    w = torch.where(y > 0.5, torch.tensor(w_pos), torch.tensor(w_neg))
    bce = nn.functional.binary_cross_entropy(y_hat, y, weight=w)
    return bce + mu * model.head.fc.weight.pow(2).sum()


if __name__ == "__main__":
    torch.manual_seed(0)
    n = 2
    visual = {m: torch.rand(n, 3, 64, 64) for m in VISUAL}
    motion = {"B": torch.randn(n, T_OBS, 4), "P": torch.randn(n, T_OBS, 36),
              "S": torch.randn(n, T_OBS, 1)}
    model = ADAPT()
    y_hat, mask = model(visual, motion)
    loss_fn(model, y_hat, torch.ones(n)).backward()
    print(f"ADAPT : OK, output = {y_hat.detach().numpy().round(2)}, "
          f"modality pairs kept per query = {int(mask[0].sum(-1)[0])}")
