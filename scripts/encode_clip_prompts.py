#!/usr/bin/env python3
"""Encode the JIGSAWS gesture prompts used by GES-Net with OpenAI CLIP."""

import argparse
import json
import os

import numpy as np
import torch


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--prompts', default='configs/jigsaws_gesture_prompts.json')
    parser.add_argument('--output', default='data/JIGSAWS/clip_gestures.npy')
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()

    try:
        import clip
    except ImportError as exc:
        raise SystemExit('Install OpenAI CLIP first: pip install git+https://github.com/openai/CLIP.git') from exc

    with open(args.prompts, encoding='utf-8') as f:
        prompt_map = json.load(f)
    ids = sorted(prompt_map, key=int)
    phrases = [f"A surgeon is {prompt_map[g]}" for g in ids]
    model, _ = clip.load('ViT-B/32', device=args.device, jit=False)
    model.eval()
    tokens = clip.tokenize(phrases).to(args.device)
    with torch.inference_mode():
        features = model.encode_text(tokens).float().cpu().numpy()
    if features.shape != (15, 512):
        raise RuntimeError(f'Expected CLIP prompt matrix (15, 512); got {features.shape}')
    os.makedirs(os.path.dirname(args.output) or '.', exist_ok=True)
    np.save(args.output, features.astype(np.float32))
    print(f'Saved {features.shape} CLIP features to {args.output}')


if __name__ == '__main__':
    main()
