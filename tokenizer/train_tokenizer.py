import os
import argparse
from typing import List, Optional
from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.trainers import BpeTrainer
from tokenizers.pre_tokenizers import ByteLevel
from tokenizers.decoders import ByteLevel as ByteLevelDecoder


SPECIAL_TOKENS = [
    "<|endoftext|>",
    "<|pad|>",
    "<|im_start|>",
    "<|im_end|>",
]


def create_base_tokenizer() -> Tokenizer:
    """Initialize an untrained BPE tokenizer with ByteLevel encoding."""
    tokenizer = Tokenizer(BPE(unk_token=None))
    tokenizer.pre_tokenizer = ByteLevel(add_prefix_space=False)
    tokenizer.decoder = ByteLevelDecoder()
    return tokenizer


def train_tokenizer_from_iterator(
    text_iterator,
    vocab_size: int = 16384,
    save_path: str = "tokenizer/tokenizer.json",
    special_tokens: Optional[List[str]] = None,
) -> Tokenizer:
    """Train BPE tokenizer on an in-memory or generator text stream."""
    if special_tokens is None:
        special_tokens = SPECIAL_TOKENS

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    tokenizer = create_base_tokenizer()
    trainer = BpeTrainer(
        vocab_size=vocab_size,
        special_tokens=special_tokens,
        show_progress=True,
        initial_alphabet=ByteLevel.alphabet(),
    )
    tokenizer.train_from_iterator(text_iterator, trainer=trainer)
    tokenizer.save(save_path)
    print(f"[Tokenizer] Successfully trained and saved tokenizer to: {save_path}")
    print(f"[Tokenizer] Vocab size: {tokenizer.get_vocab_size()}")
    return tokenizer


def train_tokenizer_from_files(
    files: List[str],
    vocab_size: int = 16384,
    save_path: str = "tokenizer/tokenizer.json",
    special_tokens: Optional[List[str]] = None,
) -> Tokenizer:
    """Train BPE tokenizer on a list of raw text files."""
    if special_tokens is None:
        special_tokens = SPECIAL_TOKENS

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    tokenizer = create_base_tokenizer()
    trainer = BpeTrainer(
        vocab_size=vocab_size,
        special_tokens=special_tokens,
        show_progress=True,
        initial_alphabet=ByteLevel.alphabet(),
    )
    tokenizer.train(files, trainer=trainer)
    tokenizer.save(save_path)
    print(f"[Tokenizer] Successfully trained from files and saved to: {save_path}")
    return tokenizer


def train_default_sample_tokenizer(
    save_path: str = "tokenizer/tokenizer.json",
    vocab_size: int = 16384,
    num_samples: int = 50000,
):
    """
    Download a sample of TinyStories from Hugging Face datasets and train the tokenizer.
    Ideal for rapid bootstrap without huge local storage.
    """
    from datasets import load_dataset

    print(f"[Tokenizer] Streaming {num_samples} samples from 'roneneldan/TinyStories'...")
    dataset = load_dataset("roneneldan/TinyStories", split="train", streaming=True)

    def text_generator():
        count = 0
        for item in dataset:
            yield item["text"]
            count += 1
            if count >= num_samples:
                break

    train_tokenizer_from_iterator(
        text_iterator=text_generator(),
        vocab_size=vocab_size,
        save_path=save_path,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train custom 16k BPE Tokenizer")
    parser.add_argument("--vocab_size", type=int, default=16384, help="Vocabulary size")
    parser.add_argument("--save_path", type=str, default="tokenizer/tokenizer.json", help="Save path")
    parser.add_argument("--num_samples", type=int, default=50000, help="Number of dataset samples")
    args = parser.parse_args()

    train_default_sample_tokenizer(
        save_path=args.save_path,
        vocab_size=args.vocab_size,
        num_samples=args.num_samples,
    )
