"""
Helper blocks shared by several approaches (graphs, drawing on images,
small stand-ins for pre-trained extractors).

Illustrative code written for the survey. It is NOT the official code of any
approach.
"""

import torch
import torch.nn as nn


# =====================================================================
# Stand-ins for frozen pre-trained extractors
# =====================================================================

class SmallCNN(nn.Module):
    """2D stand-in for a pre-trained image backbone (VGG, ResNet, VAN, Swin...).

    (B, C, H, W) -> (B, d). Used only so that the files run without
    downloading pre-trained weights.
    """

    def __init__(self, in_ch, d):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(32, d))

    def forward(self, x):
        return self.net(x)


class SmallCNN3D(nn.Module):
    """3D stand-in for a pre-trained video backbone (C3D, ResNet3D, DenseNet3D).

    (B, C, T, H, W) -> (B, d).
    """

    def __init__(self, in_ch, d):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv3d(in_ch, 16, 3, padding=1), nn.ReLU(), nn.MaxPool3d(2),
            nn.Conv3d(16, 32, 3, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool3d(1), nn.Flatten(), nn.Linear(32, d))

    def forward(self, x):
        return self.net(x)


# =====================================================================
# Input-level fusion: drawing one modality on another
# =====================================================================

def draw_boxes(images, boxes, value=1.0):
    """Draw box outlines on images (input-level fusion, 'ovl').

    images: (B, C, H, W) ; boxes: (B, K, 4) as (x1, y1, x2, y2) in [0, 1].
    Returns a new tensor; the first channel is set to `value` on the edges.
    """
    out = images.clone()
    _, _, H, W = images.shape
    for b in range(images.size(0)):
        for x1, y1, x2, y2 in boxes[b].tolist():
            c1, c2 = int(x1 * (W - 1)), int(x2 * (W - 1))
            r1, r2 = int(y1 * (H - 1)), int(y2 * (H - 1))
            c1, c2 = sorted((c1, c2))
            r1, r2 = sorted((r1, r2))
            out[b, 0, r1:r2 + 1, c1] = value
            out[b, 0, r1:r2 + 1, c2] = value
            out[b, 0, r1, c1:c2 + 1] = value
            out[b, 0, r2, c1:c2 + 1] = value
    return out


def draw_keypoints(images, keypoints, value=1.0):
    """Draw keypoints on images (input-level fusion, 'ovl').

    images: (B, C, H, W) ; keypoints: (B, J, 2) in [0, 1].
    """
    out = images.clone()
    _, _, H, W = images.shape
    for b in range(images.size(0)):
        for x, y in keypoints[b].tolist():
            r = min(max(int(y * (H - 1)), 0), H - 1)
            c = min(max(int(x * (W - 1)), 0), W - 1)
            out[b, 0, r, c] = value
    return out


# =====================================================================
# Graph blocks (structured psi)
# =====================================================================

class GraphConv(nn.Module):
    """Graph convolution X' = A_hat X W with a learned adjacency.

    The adjacency is initialised with `A0` (identity if None) and learned.
    x: (..., N, d_in) -> (..., N, d_out)
    """

    def __init__(self, n_nodes, d_in, d_out, A0=None):
        super().__init__()
        A0 = torch.eye(n_nodes) if A0 is None else A0
        self.A = nn.Parameter(A0.clone().float())
        self.W = nn.Linear(d_in, d_out)

    def forward(self, x):
        A_hat = torch.softmax(self.A, dim=-1)
        return torch.relu(self.W(torch.einsum("ij,...jd->...id", A_hat, x)))


class STGCNBlock(nn.Module):
    """Spatial graph convolution followed by a temporal convolution (kt x 1).

    x: (B, T, N, d_in) -> (B, T, N, d_out)
    """

    def __init__(self, n_nodes, d_in, d_out, kt=3, A0=None):
        super().__init__()
        self.gc = GraphConv(n_nodes, d_in, d_out, A0)
        self.tc = nn.Conv2d(d_out, d_out, (kt, 1), padding=(kt // 2, 0))

    def forward(self, x):
        x = self.gc(x)                                   # (B, T, N, d)
        x = self.tc(x.permute(0, 3, 1, 2))               # (B, d, T, N)
        return torch.relu(x).permute(0, 2, 3, 1)


# =====================================================================
# Generative psi: future trajectory prediction (TrajFusionNet family)
# =====================================================================

class TrajectoryPredictor(nn.Module):
    """Non-autoregressive predictor of future box and speed.

    Encodes the observed sequence (B, T_obs, d_in) with a Transformer
    encoder and predicts (B, T_fut, d_in) in one shot.
    """

    def __init__(self, d_in, t_obs, t_fut, d=64, layers=2, heads=4):
        super().__init__()
        self.t_fut, self.d_in = t_fut, d_in
        self.inp = nn.Linear(d_in, d)
        layer = nn.TransformerEncoderLayer(d, heads, 2 * d, batch_first=True)
        self.enc = nn.TransformerEncoder(layer, layers)
        self.out = nn.Linear(t_obs * d, t_fut * d_in)

    def forward(self, x):
        h = self.enc(self.inp(x)).flatten(1)
        return self.out(h).view(x.size(0), self.t_fut, self.d_in)
