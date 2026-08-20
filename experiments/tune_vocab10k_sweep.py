from __future__ import annotations

import csv
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from cs336_basics.model import TransformerLM


BASE = Path("/autodl-fs/data/codex-assignment1-basics")
TRAIN = BASE / "artifacts/tinystories_bpe_vocab10000/medium_train_50mb_tokens.npy"
VALID = BASE / "artifacts/tinystories_bpe_vocab10000/medium_valid_10mb_tokens.npy"
OUT_CSV = BASE / "experiments/tune_vocab10k_sweep.csv"
OUT_PLOT = BASE / "experiments/tune_vocab10k_sweep_loss.png"

CONFIG = {
    "vocab_size": 10_000,
    "context_length": 128,
    "d_model": 128,
    "num_layers": 2,
    "num_heads": 4,
    "d_ff": 384,
    "rope_theta": 10_000.0,
}
DEVICE = "cuda"
BATCH_SIZE = 64
STEPS = 2_000
EVAL_INTERVAL = 250
EVAL_BATCHES = 32
LEARNING_RATES = (1e-4, 3e-4, 6e-4)


def batch(data: np.ndarray, rng: np.random.Generator) -> tuple[torch.Tensor, torch.Tensor]:
    starts = rng.integers(0, len(data) - CONFIG["context_length"] - 1, size=BATCH_SIZE)
    x = np.stack([data[s : s + CONFIG["context_length"]] for s in starts])
    y = np.stack([data[s + 1 : s + CONFIG["context_length"] + 1] for s in starts])
    return torch.from_numpy(x.astype(np.int64, copy=False)).cuda(), torch.from_numpy(y.astype(np.int64, copy=False)).cuda()


@torch.no_grad()
def evaluate(model: torch.nn.Module, data: np.ndarray, rng: np.random.Generator) -> float:
    model.eval()
    losses = []
    for _ in range(EVAL_BATCHES):
        x, y = batch(data, rng)
        logits = model(x)
        losses.append(torch.nn.functional.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1)).item())
    model.train()
    return float(np.mean(losses))


def run_one(lr: float, index: int, train: np.ndarray, valid: np.ndarray) -> dict[str, object]:
    seed = 20260815 + index
    torch.manual_seed(seed)
    np_rng = np.random.default_rng(seed)
    model = TransformerLM(**CONFIG).to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.1)
    criterion = torch.nn.CrossEntropyLoss()
    best_valid = float("inf")
    best_step = 0
    start_time = time.time()
    rows: list[dict[str, object]] = []

    print(json.dumps({"run": index, "lr": lr, "steps": STEPS, "device": torch.cuda.get_device_name(0)}, ensure_ascii=False), flush=True)
    for step in range(1, STEPS + 1):
        x, y = batch(train, np_rng)
        optimizer.zero_grad(set_to_none=True)
        logits = model(x)
        loss = criterion(logits.reshape(-1, logits.size(-1)), y.reshape(-1))
        loss.backward()
        optimizer.step()

        if step == 1 or step % EVAL_INTERVAL == 0 or step == STEPS:
            valid_loss = evaluate(model, valid, np_rng)
            best_valid = min(best_valid, valid_loss)
            if valid_loss <= best_valid:
                best_step = step
            elapsed = time.time() - start_time
            row = {"run": index, "lr": lr, "step": step, "train_loss": loss.item(), "valid_loss": valid_loss, "ppl": math.exp(valid_loss), "elapsed_sec": elapsed}
            rows.append(row)
            print(json.dumps(row), flush=True)

    checkpoint = BASE / f"checkpoints/tune_vocab10k_lr{lr:g}_step{STEPS}.pt"
    torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(), "step": STEPS, "config": CONFIG, "lr": lr, "best_valid_loss": best_valid, "best_step": best_step}, checkpoint)
    result = {"run": index, "lr": lr, "steps": STEPS, "final_valid_loss": rows[-1]["valid_loss"], "final_ppl": rows[-1]["ppl"], "best_valid_loss": best_valid, "best_step": best_step, "checkpoint": str(checkpoint), "elapsed_sec": time.time() - start_time}
    print(json.dumps({"complete": result}), flush=True)
    return {"rows": rows, **result}


def main() -> None:
    train = np.load(TRAIN, mmap_mode="r")
    valid = np.load(VALID, mmap_mode="r")
    print(json.dumps({"train_tokens": len(train), "valid_tokens": len(valid), "config": CONFIG, "batch_size": BATCH_SIZE}, ensure_ascii=False), flush=True)
    all_rows: list[dict[str, object]] = []
    results = []
    for index, lr in enumerate(LEARNING_RATES, start=1):
        result = run_one(lr, index, train, valid)
        all_rows.extend(result.pop("rows"))
        results.append(result)
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with OUT_CSV.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=sorted(all_rows[0]))
        writer.writeheader()
        writer.writerows(all_rows)
    plt.figure(figsize=(9, 5.5))
    for lr in LEARNING_RATES:
        points = [row for row in all_rows if row["lr"] == lr]
        steps = [row["step"] for row in points]
        train_losses = [row["train_loss"] for row in points]
        valid_losses = [row["valid_loss"] for row in points]
        plt.plot(steps, train_losses, "--", marker="o", linewidth=1.3, label=f"train lr={lr:g}")
        plt.plot(steps, valid_losses, "-", marker="o", linewidth=1.8, label=f"valid lr={lr:g}")
    plt.xlabel("Training step")
    plt.ylabel("Cross-entropy loss")
    plt.title("TinyStories 10K vocabulary: learning-rate sweep")
    plt.grid(alpha=0.25)
    plt.legend(fontsize=8, ncol=2)
    plt.tight_layout()
    plt.savefig(OUT_PLOT, dpi=180)
    plt.close()
    print(json.dumps({"sweep_complete": results, "csv": str(OUT_CSV), "plot": str(OUT_PLOT)}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
