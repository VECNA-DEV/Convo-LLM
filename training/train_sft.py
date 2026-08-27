import os
import argparse
import json
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from datasets import load_dataset
from model import ModelConfig, LlamaForCausalLM
from tokenizer import TokenizerWrapper
from .checkpoint_manager import CheckpointManager


class SFTChatDataset(Dataset):
    """
    Dataset for Chat Supervised Fine-Tuning.
    Tokenizes multi-turn conversations and masks prompt tokens so loss is only computed on assistant responses.
    """

    def __init__(self, tokenizer: TokenizerWrapper, max_seq_len: int = 1024, max_samples: int = 25000):
        self.tokenizer = tokenizer
        self.max_seq_len = max_seq_len
        self.samples = []

        print(f"[SFT] Loading conversational dataset (HuggingFaceTB/smoltalk or daily_dialog)...")
        try:
            ds = load_dataset("HuggingFaceTB/smoltalk", "all", split="train", streaming=True)
            for i, row in enumerate(ds):
                if i >= max_samples:
                    break
                messages = row.get("messages", [])
                if messages:
                    self._process_conversation(messages)
        except Exception as e:
            print(f"[SFT] Note: smoltalk streaming failed ({e}), loading local fallback synthetic dialogs.")
            self._load_fallback_dialogs()

        print(f"[SFT] Prepared {len(self.samples)} training conversation samples.")

    def _process_conversation(self, messages):
        # Format turns into tokens and build loss mask
        full_text = ""
        prompt_tokens = []
        target_tokens = []

        for msg in messages:
            role = msg["role"]
            content = msg["content"]
            turn_text = f"<|im_start|>{role}\n{content}\n<|im_end|>\n"
            turn_ids = self.tokenizer.encode(turn_text)

            prompt_tokens.extend(turn_ids)
            if role == "assistant":
                # Model should predict assistant tokens
                target_tokens.extend(turn_ids)
            else:
                # Mask user/system tokens with -1 so no gradient is computed on them
                target_tokens.extend([-1] * len(turn_ids))

        if len(prompt_tokens) > self.max_seq_len:
            prompt_tokens = prompt_tokens[: self.max_seq_len]
            target_tokens = target_tokens[: self.max_seq_len]

        # Shift for next token prediction: input is tokens[:-1], target is targets[1:]
        if len(prompt_tokens) > 2:
            self.samples.append(
                (
                    torch.tensor(prompt_tokens[:-1], dtype=torch.long),
                    torch.tensor(target_tokens[1:], dtype=torch.long),
                )
            )

    def _load_fallback_dialogs(self):
        fallback_conversations = [
            [
                {"role": "user", "content": "Hello! What can you do?"},
                {"role": "assistant", "content": "Hello! I am a friendly conversational AI. I can answer questions, chat with you, and help explain concepts!"},
            ],
            [
                {"role": "user", "content": "Tell me something interesting about space."},
                {"role": "assistant", "content": "Did you know that space is completely silent? Sound waves need a medium like air or water to travel through, and space is a vacuum."},
            ],
            [
                {"role": "user", "content": "How are you feeling today?"},
                {"role": "assistant", "content": "I am feeling great and ready to help you with whatever is on your mind!"},
            ],
        ] * 200
        for conv in fallback_conversations:
            self._process_conversation(conv)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]


def pad_collate_fn(batch, pad_token_id=1):
    inputs, targets = zip(*batch)
    max_len = max(len(x) for x in inputs)

    padded_inputs = torch.full((len(inputs), max_len), pad_token_id, dtype=torch.long)
    padded_targets = torch.full((len(targets), max_len), -1, dtype=torch.long)

    for i, (inp, tgt) in enumerate(zip(inputs, targets)):
        padded_inputs[i, : len(inp)] = inp
        padded_targets[i, : len(tgt)] = tgt

    return padded_inputs, padded_targets


def train_sft(
    base_checkpoint_path: str = "checkpoints/latest_checkpoint.pt",
    model_config_path: str = "configs/model_120m.json",
    tokenizer_path: str = "tokenizer/tokenizer.json",
    save_dir: str = "checkpoints_sft",
    epochs: int = 3,
    lr: float = 3e-5,
    batch_size: int = 16,
):
    os.makedirs(save_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[SFT] Fine-tuning on device: {device}")

    model_config = ModelConfig.from_json(model_config_path)
    model = LlamaForCausalLM(model_config).to(device)

    # Load pre-trained weights
    if os.path.exists(base_checkpoint_path):
        print(f"[SFT] Loading base model weights from {base_checkpoint_path}")
        ckpt = torch.load(base_checkpoint_path, map_location=device)
        model.load_state_dict(ckpt["model_state_dict"])
    else:
        print(f"[SFT] Warning: Base checkpoint {base_checkpoint_path} not found. Starting with current weights.")

    tokenizer = TokenizerWrapper(tokenizer_path)
    dataset = SFTChatDataset(tokenizer, max_seq_len=model_config.max_seq_len)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True, collate_fn=pad_collate_fn)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    model.train()
    print(f"[SFT] Commencing Chat SFT for {epochs} epochs...")

    for epoch in range(epochs):
        total_loss = 0.0
        for step, (x, y) in enumerate(dataloader):
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=(device.type == "cuda")):
                _, loss = model(x, targets=y)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()

            total_loss += loss.item()
            if (step + 1) % 20 == 0:
                print(f"[SFT Epoch {epoch + 1}/{epochs} | Step {step + 1}/{len(dataloader)}] Loss: {loss.item():.4f}")

        avg_epoch_loss = total_loss / max(len(dataloader), 1)
        print(f"[SFT] Epoch {epoch + 1} finished. Avg Loss: {avg_epoch_loss:.4f}")

    # Save final chat-aligned model
    sft_final_path = os.path.join(save_dir, "conversational_llm_120m.pt")
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "config": model_config.to_dict(),
        },
        sft_final_path,
    )
    print(f"[SFT] Chat alignment complete! Final conversational model saved to: {sft_final_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Supervised Fine-Tuning for Chat Alignment")
    parser.add_argument("--base_checkpoint", type=str, default="checkpoints/latest_checkpoint.pt")
    parser.add_argument("--model_config", type=str, default="configs/model_120m.json")
    parser.add_argument("--tokenizer_path", type=str, default="tokenizer/tokenizer.json")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=3e-5)
    args = parser.parse_args()

    train_sft(
        base_checkpoint_path=args.base_checkpoint,
        model_config_path=args.model_config,
        tokenizer_path=args.tokenizer_path,
        epochs=args.epochs,
        lr=args.lr,
    )
