"""
Kaggle Dual-T4 Training Runner for Custom 120M Conversational LLM.
This script is designed to be executed inside a Kaggle notebook cell.
"""

import os
import sys
import subprocess
import torch

def setup_environment():
    print("=" * 60)
    print("  Initializing Kaggle Dual-T4 Environment")
    print("=" * 60)
    
    # Check GPUs
    gpu_count = torch.cuda.device_count()
    print(f"[Hardware] Detected {gpu_count} CUDA GPU(s):")
    for i in range(gpu_count):
        print(f"  GPU {i}: {torch.cuda.get_device_name(i)} ({torch.cuda.get_device_properties(i).total_memory / 1e9:.1f} GB VRAM)")

    # Install necessary packages
    print("\n[Setup] Installing packages...")
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "tokenizers", "datasets", "transformers"])
    print("[Setup] Environment ready!")


def run_kaggle_pipeline():
    setup_environment()
    
    os.makedirs("checkpoints", exist_ok=True)
    os.makedirs("data/shards", exist_ok=True)
    os.makedirs("tokenizer", exist_ok=True)
    
    # Step 1: Train Tokenizer if not exists
    if not os.path.exists("tokenizer/tokenizer.json"):
        print("\n" + "=" * 60)
        print(" Step 1: Training Custom 16k BPE Tokenizer")
        print("=" * 60)
        from tokenizer import train_default_sample_tokenizer
        train_default_sample_tokenizer(
            save_path="tokenizer/tokenizer.json",
            vocab_size=16384,
            num_samples=75000,
        )

    # Step 2: Prepare Binary Dataset Shards
    shards = [f for f in os.listdir("data/shards") if f.endswith(".bin")]
    if not shards:
        print("\n" + "=" * 60)
        print(" Step 2: Downloading & Tokenizing Dataset Shards")
        print("=" * 60)
        from data.prepare_data import prepare_dataset
        # First target: ~300M tokens for Readable English milestone
        prepare_dataset(
            tokenizer_path="tokenizer/tokenizer.json",
            output_dir="data/shards",
            tokens_per_shard=30_000_000,
            max_tokens=300_000_000,
            val_tokens=5_000_000,
        )

    # Step 3: Launch Pretraining
    print("\n" + "=" * 60)
    print(" Step 3: Starting Pretraining Loop (with Live Fluency Probes)")
    print("=" * 60)
    from training.train_pretrain import train
    train(
        model_config_path="configs/model_120m.json",
        train_config_path="configs/train_config.json",
        tokenizer_path="tokenizer/tokenizer.json",
        resume=True,
    )

    # Step 4: Run Chat SFT Alignment
    print("\n" + "=" * 60)
    print(" Step 4: Supervised Fine-Tuning for Chat Alignment")
    print("=" * 60)
    from training.train_sft import train_sft
    train_sft(
        base_checkpoint_path="checkpoints/latest_checkpoint.pt",
        model_config_path="configs/model_120m.json",
        tokenizer_path="tokenizer/tokenizer.json",
        save_dir="checkpoints_sft",
        epochs=3,
        lr=3e-5,
    )
    print("\n[Complete] Full training and chat alignment finished!")


if __name__ == "__main__":
    run_kaggle_pipeline()
