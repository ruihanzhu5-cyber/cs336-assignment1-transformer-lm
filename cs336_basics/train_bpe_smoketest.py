from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from cs336_basics.tokenizer import Tokenizer, train_bpe


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a small BPE tokenizer smoke test")
    parser.add_argument("--input", type=Path, default=Path("tests/fixtures/tinystories_sample_5M.txt"))
    parser.add_argument("--vocab-size", type=int, default=2000)
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/smoketest_bpe_5mb_vocab2000"))
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    started = time.perf_counter()
    vocab, merges = train_bpe(args.input, args.vocab_size, ["<|endoftext|>"])
    elapsed = time.perf_counter() - started

    vocab_path = args.output_dir / "smoketest_vocab.json"
    merges_path = args.output_dir / "smoketest_merges.txt"
    vocab_path.write_text(json.dumps({str(i): token.hex() for i, token in vocab.items()}, indent=2), encoding="utf-8")
    merges_path.write_text("".join(f"{left.hex()} {right.hex()}\n" for left, right in merges), encoding="utf-8")

    tokenizer = Tokenizer.from_files(vocab_path, merges_path, ["<|endoftext|>"])
    sample = "Once upon a time, there was a little girl.<|endoftext|>"
    ids = tokenizer.encode(sample)
    decoded = tokenizer.decode(ids)
    result = {
        "label": "smoketest",
        "input": str(args.input),
        "input_bytes": args.input.stat().st_size,
        "vocab_size": len(vocab),
        "merges": len(merges),
        "elapsed_seconds": round(elapsed, 3),
        "sample_token_count": len(ids),
        "roundtrip_ok": decoded == sample,
    }
    (args.output_dir / "smoketest_result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
