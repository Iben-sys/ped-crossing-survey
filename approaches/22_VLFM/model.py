"""
VLFM (Azarmi et al., IEEE IV 2025) - illustrative re-implementation.

NOT the official code (no official code was found).

Coding in the survey (Table 3):
    Modalities V, S, Txt | psi FM | Phi ovl, prompt (in) | T (VLM) | g text | L none | P

    psi : frozen foundation vision-language model (GPT-4V, GPT-4 mini,
          LLaVA-Next 7B and 3B), used zero-shot, without training
    Phi : fusion in the prompt: a red box is drawn around the pedestrian on
          the images (overlay), and the speed and behavioural cues are
          converted to text
    T   : temporal reasoning delegated to the VLM ("over the last X
          frames") ; 16 observed images
    g   : textual answer of the VLM ("crossing" / "not crossing")
    L   : no loss ; the prompt is optimised by APE (Monte-Carlo search over
          40 iterations, score = accuracy + alpha * confidence) on the
          validation sets

This file does NOT call any VLM. `query_vlm` is a stub that must be
replaced by a call to a real model. The file shows how the inputs are
fused (box drawn on the frames, speed written as text), how the answer is
read, and how a prompt is scored.
"""

import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from common.blocks import draw_boxes  # noqa: E402

T_OBS = 16


def fuse_inputs(frames, boxes, speeds):
    """Phi_ovl + Phi_prompt: draw the box on each frame, speed as text."""
    drawn = [draw_boxes(frames[t:t + 1], boxes[t:t + 1].unsqueeze(1))[0]
             for t in range(frames.size(0))]
    speed_txt = ", ".join(f"{v:.1f}" for v in speeds.tolist())
    prompt = (f"These are the last {frames.size(0)} frames. The pedestrian is "
              f"inside the red box. Ego-vehicle speed (km/h): {speed_txt}. "
              f"Answer 'crossing' or 'not crossing'.")
    return torch.stack(drawn), prompt


def query_vlm(images, prompt):
    """STUB: replace with a call to a vision-language model."""
    return "not crossing"


def read_answer(text):
    """g: the label is read from the textual answer."""
    t = text.lower()
    return 0 if "not crossing" in t else (1 if "crossing" in t else None)


def score_prompt(predictions, labels, confidences, alpha=0.1):
    """APE score used to compare candidate prompts."""
    acc = sum(int(p == y) for p, y in zip(predictions, labels)) / len(labels)
    return acc + alpha * sum(confidences) / len(confidences)


if __name__ == "__main__":
    torch.manual_seed(0)
    frames = torch.rand(T_OBS, 3, 64, 64)
    boxes = torch.tensor([[0.4, 0.3, 0.6, 0.9]] * T_OBS)
    speeds = torch.linspace(30, 20, T_OBS)
    images, prompt = fuse_inputs(frames, boxes, speeds)
    label = read_answer(query_vlm(images, prompt))
    print(f"VLFM : OK, label read from the stub answer = {label}")
    print(f"  example prompt: {prompt[:90]}...")
