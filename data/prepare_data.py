import os
import argparse
import numpy as np
from tqdm import tqdm
from typing import Generator
from datasets import load_dataset
from tokenizer.tokenizer_wrapper import TokenizerWrapper


def write_tokens_to_shard(tokens: list, shard_path: str):
    """Write an array of integer token IDs into uint16 binary file."""
    arr = np.array(tokens, dtype=np.uint16)
    with open(shard_path, "wb") as f:
        f.write(arr.tobytes())


def stream_tinystories(split: str = "train") -> Generator[str, None, None]:
    """Stream text from roneneldan/TinyStories."""
    print(f"[Data] Loading TinyStories ({split})...")
    ds = load_dataset("roneneldan/TinyStories", split=split, streaming=True)
    for row in ds:
        yield row["text"]


def stream_smollm_corpus(sample_name: str = "cosmopedia-v2") -> Generator[str, None, None]:
    """Stream text from HuggingFaceTB/smollm-corpus or cosmopedia."""
    print(f"[Data] Loading SmolLM sample ({sample_name})...")
    try:
        ds = load_dataset("HuggingFaceTB/smollm-corpus", sample_name, split="train", streaming=True)
        for row in ds:
            yield row["text"]
    except Exception as e:
        print(f"[Data] Warning: Could not stream smollm-corpus ({e}). Falling back to TinyStories.")


def prepare_dataset(
    tokenizer_path: str = "tokenizer/tokenizer.json",
    output_dir: str = "data/shards",
    tokens_per_shard: int = 50_000_000,
    max_tokens: int = 300_000_000,
    val_tokens: int = 5_000_000,
):
    """
    Tokenize dataset streams and serialize into uint16 binary shards.
    """
    os.makedirs(output_dir, exist_ok=True)
    tokenizer = TokenizerWrapper(tokenizer_path)
    eos_id = tokenizer.eos_id

    print(f"[Data] Starting tokenization pipeline...")
    print(f"[Data] Target: {max_tokens:,} tokens ({tokens_per_shard:,} per shard)")

    train_shard_idx = 0
    val_shard_idx = 0

    current_train_tokens = []
    current_val_tokens = []
    total_train_written = 0
    total_val_written = 0

    # Stream sources
    generators = [
        stream_tinystories("train"),
        stream_tinystories("train"),  # multi-epoch / variety
    ]

    pbar = tqdm(total=max_tokens, desc="Pretraining Tokens", unit="tok")

    for gen in generators:
        for text in gen:
            if total_train_written >= max_tokens:
                break

            # Encode text
            token_ids = tokenizer.encode(text)
            if not token_ids:
                continue
            token_ids.append(eos_id)

            # Assign to validation or training
            if total_val_written < val_tokens:
                current_val_tokens.extend(token_ids)
                total_val_written += len(token_ids)
                if len(current_val_tokens) >= tokens_per_shard or total_val_written >= val_tokens:
                    val_path = os.path.join(output_dir, f"val_{val_shard_idx:03d}.bin")
                    write_tokens_to_shard(current_val_tokens, val_path)
                    print(f"\n[Data] Saved validation shard: {val_path} ({len(current_val_tokens):,} tokens)")
                    current_val_tokens = []
                    val_shard_idx += 1
            else:
                current_train_tokens.extend(token_ids)
                total_train_written += len(token_ids)
                pbar.update(len(token_ids))

                if len(current_train_tokens) >= tokens_per_shard:
                    train_path = os.path.join(output_dir, f"train_{train_shard_idx:03d}.bin")
                    write_tokens_to_shard(current_train_tokens, train_path)
                    print(f"\n[Data] Saved training shard: {train_path} ({len(current_train_tokens):,} tokens)")
                    current_train_tokens = []
                    train_shard_idx += 1

        if total_train_written >= max_tokens:
            break

    # Flush remaining tokens
    if current_train_tokens:
        train_path = os.path.join(output_dir, f"train_{train_shard_idx:03d}.bin")
        write_tokens_to_shard(current_train_tokens, train_path)
        print(f"\n[Data] Saved final training shard: {train_path} ({len(current_train_tokens):,} tokens)")

    pbar.close()
    print(f"\n[Data] Done! Generated {total_train_written:,} train tokens and {total_val_written:,} val tokens.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Prepare tokenized binary dataset shards")
    parser.add_argument("--tokenizer_path", type=str, default="tokenizer/tokenizer.json")
    parser.add_argument("--output_dir", type=str, default="data/shards")
    parser.add_argument("--tokens_per_shard", type=int, default=25_000_000)
    parser.add_argument("--max_tokens", type=int, default=100_000_000)
    parser.add_argument("--val_tokens", type=int, default=2_000_000)
    args = parser.parse_args()

    prepare_dataset(
        tokenizer_path=args.tokenizer_path,
        output_dir=args.output_dir,
        tokens_per_shard=args.tokens_per_shard,
        max_tokens=args.max_tokens,
        val_tokens=args.val_tokens,
    )
