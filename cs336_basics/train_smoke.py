from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch
from torch.nn import functional as F

from cs336_basics.model import TransformerLM


def main() -> None:
    parser = argparse.ArgumentParser(description="Small CPU training smoke test")
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--context-length", type=int, default=64)
    parser.add_argument("--data-bytes", type=int, default=1_000_000)
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/smoketest_cpu_50steps.pt"))
    args = parser.parse_args()

    torch.manual_seed(42)
    torch.set_num_threads(min(10, torch.get_num_threads()))
    raw = Path("data/TinyStoriesV2-GPT4-train.txt").read_bytes()[: args.data_bytes]
    data = torch.frombuffer(bytearray(raw), dtype=torch.uint8).long()
    model = TransformerLM(256, args.context_length, 64, 2, 4, 172)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.1)
    started = time.perf_counter()
    first_loss = None
    for step in range(1, args.steps + 1):
        starts = torch.randint(0, len(data) - args.context_length - 1, (args.batch_size,))
        x = torch.stack([data[i : i + args.context_length] for i in starts])
        y = torch.stack([data[i + 1 : i + args.context_length + 1] for i in starts])
        loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        first_loss = loss.item() if first_loss is None else first_loss
        if step == 1 or step % 10 == 0 or step == args.steps:
            print(f"step={step:4d} loss={loss.item():.4f}", flush=True)
    elapsed = time.perf_counter() - started
    args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(), "step": args.steps}, args.checkpoint)
    print(f"first_loss={first_loss:.4f} final_loss={loss.item():.4f} elapsed={elapsed:.1f}s checkpoint={args.checkpoint}")


if __name__ == "__main__":
    main()
