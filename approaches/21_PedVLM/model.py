"""
PedVLM (Munir et al., IEEE OJ-ITS 2025) - illustrative re-implementation.

NOT the official code. Official code: https://github.com/munirfarzeen/Ped_VLM.

Coding in the survey (Table 3):
    Modalities I, OF, Txt | psi FM | Phi prompt (in) | T SA | g text | L MT | P

    psi : foundation model: CLIP-ViT encoder (images and optical flow)
          + T5-Base language model, initialised pre-trained and fine-tuned
          end to end
    Phi : the non-visual modalities are written in the text prompt
          (boxes of the last 5 images as integers, ANNOTATED scene and
          pedestrian attributes) ; gated attention pooling (K = 128) of the
          visual embeddings, then vision-text integration in the T5 encoder
    T   : self-attention (T5 encoder-decoder)
    g   : text generation (T5) + binary intention head
    L   : (1 - lambda) L_T5 + lambda L_int  (sequence cross-entropy + BCE),
          lambda = 0.5

This file does NOT contain CLIP or T5. It shows (1) how the prompt is
built, (2) the gated attention pooling and (3) the intention head, with a
small Transformer standing in for the T5 encoder.
"""

import os
import sys

import torch
import torch.nn as nn

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from common.operators import SigmoidHead  # noqa: E402

D, K, VOCAB, N_TOKENS = 128, 128, 1000, 64


def build_prompt(boxes, attributes):
    """Phi at the input level: non-visual modalities written as text.

    boxes: list of the 5 last boxes [(x1, y1, x2, y2), ...] ;
    attributes: dict of annotated attributes. The wording is illustrative.
    """
    box_txt = "; ".join(",".join(str(int(v)) for v in b) for b in boxes)
    att_txt = ", ".join(f"{k}: {v}" for k, v in attributes.items())
    return (f"Pedestrian boxes in the last 5 frames: {box_txt}. "
            f"Context: {att_txt}. Will the pedestrian cross?")


class GatedAttentionPooling(nn.Module):
    """a = softmax(w^T (tanh(V h) * sigmoid(U h))), pooled = sum a h."""

    def __init__(self):
        super().__init__()
        self.V, self.U = nn.Linear(D, K), nn.Linear(D, K)
        self.w = nn.Linear(K, 1)

    def forward(self, h):                  # (B, N, D)
        a = self.w(torch.tanh(self.V(h)) * torch.sigmoid(self.U(h)))
        return (torch.softmax(a, dim=1) * h).sum(dim=1, keepdim=True)


class PedVLMSketch(nn.Module):
    def __init__(self):
        super().__init__()
        self.pool_img = GatedAttentionPooling()
        self.pool_flow = GatedAttentionPooling()
        self.tok = nn.Embedding(VOCAB, D)              # stand-in tokenizer
        layer = nn.TransformerEncoderLayer(D, 4, 2 * D, batch_first=True)
        self.t5_stand_in = nn.TransformerEncoder(layer, 2)
        self.int_head = SigmoidHead(D)

    def forward(self, img_emb, flow_emb, token_ids):
        v = torch.cat([self.pool_img(img_emb), self.pool_flow(flow_emb)], 1)
        h = self.t5_stand_in(torch.cat([v, self.tok(token_ids)], dim=1))
        return self.int_head(h.mean(dim=1))


if __name__ == "__main__":
    torch.manual_seed(0)
    prompt = build_prompt([(100, 200, 140, 300)] * 5,
                          {"crosswalk": "yes", "gaze": "looking"})
    n = 2
    img_emb = torch.randn(n, 50, D)        # stand-in CLIP-ViT patch embeddings
    flow_emb = torch.randn(n, 50, D)
    token_ids = torch.randint(0, VOCAB, (n, N_TOKENS))
    model = PedVLMSketch()
    p = model(img_emb, flow_emb, token_ids)
    nn.functional.binary_cross_entropy(p, torch.ones(n)).backward()
    print(f"PedVLM : OK, output = {p.detach().numpy().round(2)}")
    print(f"  example prompt: {prompt}")
