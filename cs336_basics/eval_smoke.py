from __future__ import annotations

import argparse
import math
from pathlib import Path

import torch
from torch.nn import functional as F

from cs336_basics.model import TransformerLM


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/smoketest_cpu_100steps.pt"))
    parser.add_argument("--batches", type=int, default=100)
    parser.add_argument("--prompt", default="Once upon a time")
    parser.add_argument("--generate", type=int, default=160)
    parser.add_argument("--temperature", type=float, default=0.8)
    args = parser.parse_args()

    torch.manual_seed(123)
    context_length = 64
    model = TransformerLM(256, context_length, 64, 2, 4, 172)
    state = torch.load(args.checkpoint, map_location="cpu")
    model.load_state_dict(state["model"])
    model.eval()

    valid = torch.frombuffer(bytearray(Path("data/TinyStoriesV2-GPT4-valid.txt").read_bytes()), dtype=torch.uint8).long()
    losses: list[float] = []
    with torch.inference_mode():
        for _ in range(args.batches):
            starts = torch.randint(0, len(valid) - context_length - 1, (4,))
            x = torch.stack([valid[i : i + context_length] for i in starts])
            y = torch.stack([valid[i + 1 : i + context_length + 1] for i in starts])
            losses.append(F.cross_entropy(model(x).flatten(0, 1), y.flatten()).item())

        tokens = list(args.prompt.encode("utf-8"))
        for _ in range(args.generate):
            x = torch.tensor(tokens[-context_length:], dtype=torch.long).unsqueeze(0)
            logits = model(x)[0, -1] / args.temperature
            next_token = torch.multinomial(torch.softmax(logits, dim=-1), 1).item()
            tokens.append(next_token)

    loss = sum(losses) / len(losses)
    print(f"checkpoint_step={state['step']}")
    print(f"validation_batches={args.batches} validation_loss={loss:.4f} perplexity={math.exp(loss):.2f}")
    print("--- generated sample ---")
    print(bytes(tokens).decode("utf-8", errors="replace"))


if __name__ == "__main__":
    main()
