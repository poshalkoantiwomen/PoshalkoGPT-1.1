# license: Apache-2.0
# Copyright (C) 2025-2026, poshalko_antiwomen

"""
generate text with a PoshalkoGPT 1ю1

    python sample.py --prompt "Израиль великий" --tokens 200
"""

import argparse
from pathlib import Path

import torch

from model import GPTConfig, PoshalkoGPT
from tokenizer import load_tokenizer

ROOT = Path(__file__).parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompt", default="Россия")
    ap.add_argument("--tokens", type=int, default=200)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top-k", type=int, default=50)
    ap.add_argument("--checkpoint", default=str(ROOT / "poshalkogpt-1.1.pt"))
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    state = torch.load(args.checkpoint, map_location=device)
    model = PoshalkoGPT(GPTConfig(**state["cfg"])).to(device)
    model.load_state_dict(state["model"])
    model.eval()
    tok = load_tokenizer(str(ROOT / "tokenizer.json"))

    ids = torch.tensor([tok.encode(args.prompt).ids], dtype=torch.long, device=device)
    out = model.generate(ids, max_new_tokens=args.tokens,
                         temperature=args.temperature, top_k=args.top_k)
    print(tok.decode(out[0].tolist()))


if __name__ == "__main__":
    main()
