from __future__ import annotations

import argparse
import csv
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from cs336_basics.model import TransformerLM
from cs336_basics.tokenizer import Tokenizer


def encode_file(tokenizer: Tokenizer, source: Path, limit: int) -> torch.Tensor:
    text = source.read_bytes()[:limit].decode("utf-8", errors="ignore")
    print(f"[smoketest] 正在 BPE 编码 {source}（{len(text.encode('utf-8')):,} bytes）...", flush=True)
    started = time.perf_counter()
    ids = tokenizer.encode(text)
    print(f"[smoketest] 编码完成：{len(ids):,} tokens，耗时 {time.perf_counter()-started:.2f}s", flush=True)
    return torch.tensor(ids, dtype=torch.long)


def sample_batch(data: torch.Tensor, batch_size: int, context: int) -> tuple[torch.Tensor, torch.Tensor]:
    starts = torch.randint(0, len(data) - context - 1, (batch_size,))
    x = torch.stack([data[i:i + context] for i in starts])
    y = torch.stack([data[i + 1:i + context + 1] for i in starts])
    return x, y


@torch.inference_mode()
def evaluate(model: TransformerLM, data: torch.Tensor, batches: int, batch_size: int, context: int) -> float:
    model.eval()
    losses = []
    for _ in range(batches):
        x, y = sample_batch(data, batch_size, context)
        losses.append(F.cross_entropy(model(x).flatten(0, 1), y.flatten()).item())
    model.train()
    return sum(losses) / len(losses)


@torch.inference_mode()
def generate(model: TransformerLM, tokenizer: Tokenizer, prompt: str, count: int, temperature: float, top_k: int) -> str:
    model.eval()
    ids = tokenizer.encode(prompt)
    for _ in range(count):
        x = torch.tensor(ids[-model.context_length:], dtype=torch.long).unsqueeze(0)
        logits = model(x)[0, -1] / temperature
        cutoff = torch.topk(logits, min(top_k, logits.numel())).values[-1]
        logits = logits.masked_fill(logits < cutoff, -torch.inf)
        ids.append(torch.multinomial(torch.softmax(logits, -1), 1).item())
        if tokenizer.decode([ids[-1]]) == "<|endoftext|>":
            break
    return tokenizer.decode(ids)


def main() -> None:
    parser = argparse.ArgumentParser(description="Visible BPE language-model smoke test")
    parser.add_argument("--total-steps", type=int, default=2_000)
    parser.add_argument("--max-lr", type=float, default=3e-4)
    parser.add_argument("--min-lr", type=float, default=3e-5)
    parser.add_argument("--warmup-steps", type=int, default=100)
    parser.add_argument("--run-name", default="smoketest_lr_base")
    parser.add_argument("--num-layers", type=int, default=2)
    parser.add_argument("--artifact-dir", type=Path, default=Path("artifacts/smoketest_bpe_5mb_vocab2000"))
    parser.add_argument("--vocab-size", type=int, default=2000)
    parser.add_argument("--train-bytes", type=int, default=5_000_000)
    parser.add_argument("--valid-bytes", type=int, default=1_000_000)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--checkpoint-every", type=int, default=250)
    args = parser.parse_args()
    torch.manual_seed(42)
    torch.set_num_threads(min(10, torch.get_num_threads()))

    artifact = args.artifact_dir
    tokenizer = Tokenizer.from_files(artifact / "smoketest_vocab.json", artifact / "smoketest_merges.txt", ["<|endoftext|>"])
    train = encode_file(tokenizer, Path("data/TinyStoriesV2-GPT4-train.txt"), args.train_bytes)
    valid = encode_file(tokenizer, Path("data/TinyStoriesV2-GPT4-valid.txt"), args.valid_bytes)
    np.save(artifact / "smoketest_train_tokens.npy", train.numpy().astype(np.uint16))
    np.save(artifact / "smoketest_valid_tokens.npy", valid.numpy().astype(np.uint16))

    config = dict(vocab_size=args.vocab_size, context_length=128, d_model=96, num_layers=args.num_layers, num_heads=4, d_ff=256, rope_theta=10000.0)
    model = TransformerLM(**config)
    schedule = {
        "total_steps": args.total_steps,
        "max_lr": args.max_lr,
        "min_lr": args.min_lr,
        "warmup_steps": args.warmup_steps,
    }
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.max_lr, weight_decay=0.1)
    start_step = 0
    if args.resume:
        state = torch.load(args.resume, map_location="cpu")
        if state.get("architecture") != "rope":
            raise ValueError("只能恢复使用 RoPE 架构的新 checkpoint")
        if state.get("schedule") != schedule:
            raise ValueError(f"checkpoint 学习率计划 {state.get('schedule')} 与当前计划 {schedule} 不一致")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        start_step = int(state["step"])
        print(f"[smoketest] 从 step={start_step} 恢复训练", flush=True)
    parameters = sum(p.numel() for p in model.parameters())
    if start_step >= args.total_steps:
        raise ValueError("checkpoint 已达到或超过 --total-steps")
    print(f"[smoketest] run={args.run_name} 参数量={parameters:,}；训练 step {start_step + 1} -> {args.total_steps}", flush=True)
    print(f"[smoketest] 固定计划：warmup={args.warmup_steps}, max_lr={args.max_lr:.2e}, min_lr={args.min_lr:.2e}", flush=True)
    started = time.perf_counter()
    first_loss = 0.0
    log_path = Path("experiments") / f"{args.run_name}_metrics.csv"
    log_path.parent.mkdir(exist_ok=True)
    write_header = not log_path.exists() or start_step == 0
    log_file = log_path.open("a" if start_step else "w", newline="", encoding="utf-8")
    writer = csv.DictWriter(log_file, fieldnames=["step", "learning_rate", "train_loss", "validation_loss", "perplexity"])
    if write_header:
        writer.writeheader()
    for step in range(start_step + 1, args.total_steps + 1):
        if step <= args.warmup_steps:
            lr = args.max_lr * step / args.warmup_steps
        else:
            progress = (step - args.warmup_steps) / max(1, args.total_steps - args.warmup_steps)
            lr = args.min_lr + 0.5 * (args.max_lr - args.min_lr) * (1 + math.cos(math.pi * progress))
        for group in optimizer.param_groups:
            group["lr"] = lr
        x, y = sample_batch(train, 8, config["context_length"])
        loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
        first_loss = loss.item() if step == 1 else first_loss
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if step == start_step + 1 or step % 25 == 0 or step == args.total_steps:
            val_loss = evaluate(model, valid, 10, 8, config["context_length"])
            print(f"[smoketest] step={step:4d} lr={lr:.2e} train_loss={loss.item():.4f} val_loss={val_loss:.4f} ppl={math.exp(val_loss):.2f}", flush=True)
            writer.writerow({"step": step, "learning_rate": lr, "train_loss": loss.item(), "validation_loss": val_loss, "perplexity": math.exp(val_loss)})
            log_file.flush()
        if step % args.checkpoint_every == 0:
            interim = Path(f"checkpoints/{args.run_name}_step{step}.pt")
            torch.save({"label": "smoketest", "architecture": "rope", "model": model.state_dict(), "optimizer": optimizer.state_dict(), "step": step, "config": config, "schedule": schedule, "run_name": args.run_name}, interim)

    log_file.close()
    final_val = evaluate(model, valid, 50, 8, config["context_length"])
    checkpoint = Path(f"checkpoints/{args.run_name}_step{args.total_steps}.pt")
    checkpoint.parent.mkdir(exist_ok=True)
    torch.save({"label": "smoketest", "architecture": "rope", "model": model.state_dict(), "optimizer": optimizer.state_dict(), "step": args.total_steps, "config": config, "schedule": schedule, "run_name": args.run_name}, checkpoint)
    sample = generate(model, tokenizer, "Once upon a time", 80, 0.8, 50)
    result = {"label": "smoketest", "run_name": args.run_name, "architecture": "rope", "schedule": schedule, "steps": args.total_steps, "parameters": parameters, "first_loss": first_loss, "final_train_loss": loss.item(), "validation_loss": final_val, "perplexity": math.exp(final_val), "elapsed_seconds": time.perf_counter()-started, "sample": sample}
    Path(f"experiments/{args.run_name}_result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print("\n[smoketest] ===== 最终生成样例 =====", flush=True)
    print(sample, flush=True)
    print(f"[smoketest] checkpoint: {checkpoint}", flush=True)


if __name__ == "__main__":
    main()
