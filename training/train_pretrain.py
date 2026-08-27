import os
import time
import math
import argparse
import json
import torch
import torch.nn as nn
import torch.nn.functional as F
from model import ModelConfig, LlamaForCausalLM
from data.dataloader import MultiShardDataLoader
from tokenizer import TokenizerWrapper
from .checkpoint_manager import CheckpointManager


def get_lr(step: int, warmup_steps: int, max_steps: int, max_lr: float, min_lr: float) -> float:
    """Cosine learning rate schedule with linear warmup."""
    if step < warmup_steps:
        return max_lr * (step + 1) / (warmup_steps + 1)
    if step > max_steps:
        return min_lr
    decay_ratio = (step - warmup_steps) / (max_steps - warmup_steps)
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
    return min_lr + coeff * (max_lr - min_lr)


def configure_optimizers(model: nn.Module, weight_decay: float, learning_rate: float, betas: tuple) -> torch.optim.Optimizer:
    """Separate parameters that receive weight decay from 1D biases and normalization scales."""
    decay = set()
    no_decay = set()
    whitelist_weight_modules = (nn.Linear,)
    blacklist_weight_modules = (nn.Embedding,)

    for mn, m in model.named_modules():
        for pn, p in m.named_parameters():
            fpn = f"{mn}.{pn}" if mn else pn
            if not p.requires_grad:
                continue
            if pn.endswith("bias"):
                no_decay.add(fpn)
            elif pn.endswith("weight") and isinstance(m, whitelist_weight_modules):
                decay.add(fpn)
            elif pn.endswith("weight") and isinstance(m, blacklist_weight_modules):
                decay.add(fpn)
            else:
                no_decay.add(fpn)

    param_dict = {pn: p for pn, p in model.named_parameters() if p.requires_grad}
    optim_groups = [
        {"params": [param_dict[pn] for pn in sorted(list(decay))], "weight_decay": weight_decay},
        {"params": [param_dict[pn] for pn in sorted(list(no_decay))], "weight_decay": 0.0},
    ]
    optimizer = torch.optim.AdamW(optim_groups, lr=learning_rate, betas=betas)
    return optimizer


@torch.no_grad()
def generate_sample(
    model: nn.Module,
    tokenizer: TokenizerWrapper,
    prompt: str,
    max_new_tokens: int = 40,
    temperature: float = 0.8,
    top_k: int = 40,
    device: torch.device = torch.device("cpu"),
) -> str:
    """Simple greedy/top-k sampling for live progress inspection during training."""
    model.eval()
    tokens = tokenizer.encode(prompt)
    if not tokens:
        tokens = [tokenizer.eos_id or 0]

    input_ids = torch.tensor([tokens], dtype=torch.long, device=device)

    for _ in range(max_new_tokens):
        if input_ids.size(1) >= model.config.max_seq_len:
            break
        logits, _ = model(input_ids)
        next_token_logits = logits[:, -1, :] / max(temperature, 1e-5)

        if top_k > 0:
            v, _ = torch.topk(next_token_logits, min(top_k, next_token_logits.size(-1)))
            next_token_logits[next_token_logits < v[:, [-1]]] = -float("Inf")

        probs = F.softmax(next_token_logits, dim=-1)
        next_token = torch.multinomial(probs, num_samples=1)

        input_ids = torch.cat([input_ids, next_token], dim=1)
        if next_token.item() == tokenizer.eos_id:
            break

    generated_text = tokenizer.decode(input_ids[0].tolist(), skip_special_tokens=True)
    model.train()
    return generated_text


def train(
    model_config_path: str = "configs/model_120m.json",
    train_config_path: str = "configs/train_config.json",
    tokenizer_path: str = "tokenizer/tokenizer.json",
    resume: bool = True,
):
    # Load configurations
    model_config = ModelConfig.from_json(model_config_path)
    with open(train_config_path, "r", encoding="utf-8") as f:
        t_conf = json.load(f)

    # Hardware setup
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Trainer] Using device: {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")

    # Initialize model
    model = LlamaForCausalLM(model_config).to(device)
    print(f"[Trainer] Initialized model with {model.get_num_params():,} total parameters (~{model.get_num_params() / 1e6:.1f}M)")

    # Optimizer & Scaler
    optimizer = configure_optimizers(
        model,
        weight_decay=t_conf.get("weight_decay", 0.1),
        learning_rate=t_conf.get("learning_rate", 5e-4),
        betas=(t_conf.get("beta1", 0.9), t_conf.get("beta2", 0.95)),
    )
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    # Checkpoint manager & Auto-resume
    ckpt_mgr = CheckpointManager(save_dir=t_conf.get("save_dir", "checkpoints"))
    start_step = 0
    if resume:
        start_step, _ = ckpt_mgr.load_latest(model, optimizer=optimizer, device=device)

    # Data loaders
    data_dir = t_conf.get("data_dir", "data/shards")
    train_loader = MultiShardDataLoader(
        shard_dir=data_dir,
        split="train",
        seq_len=model_config.max_seq_len,
        batch_size=t_conf.get("batch_size", 32),
    )

    # Tokenizer for live sampling probes
    tokenizer = TokenizerWrapper(tokenizer_path) if os.path.exists(tokenizer_path) else None

    # Training loop state
    max_steps = t_conf.get("max_steps", 25000)
    grad_accum_steps = t_conf.get("grad_accum_steps", 4)
    log_interval = t_conf.get("log_interval", 10)
    sample_interval = t_conf.get("sample_interval", 500)
    checkpoint_interval = t_conf.get("checkpoint_interval", 1000)

    print(f"[Trainer] Commencing training from step {start_step} to {max_steps}...")
    tokens_per_step = t_conf.get("batch_size", 32) * model_config.max_seq_len * grad_accum_steps
    print(f"[Trainer] Effective throughput per optimization step: {tokens_per_step:,} tokens")

    model.train()
    running_loss = 0.0
    start_time = time.time()

    for step in range(start_step, max_steps):
        # Update dynamic learning rate
        lr = get_lr(
            step,
            warmup_steps=t_conf.get("warmup_steps", 1000),
            max_steps=max_steps,
            max_lr=t_conf.get("learning_rate", 5e-4),
            min_lr=t_conf.get("min_lr", 5e-5),
        )
        for param_group in optimizer.param_groups:
            param_group["lr"] = lr

        optimizer.zero_grad(set_to_none=True)
        accum_loss = 0.0

        # Gradient accumulation micro-steps
        for micro_step in range(grad_accum_steps):
            x, y = train_loader.get_batch()
            x, y = x.to(device), y.to(device)

            with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=(device.type == "cuda")):
                _, loss = model(x, targets=y)
                loss = loss / grad_accum_steps

            accum_loss += loss.item()
            scaler.scale(loss).backward()

        # Gradient clipping and optimizer step
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=t_conf.get("grad_clip", 1.0))
        scaler.step(optimizer)
        scaler.update()

        running_loss += accum_loss

        # Logging
        if (step + 1) % log_interval == 0:
            avg_loss = running_loss / log_interval
            elapsed = time.time() - start_time
            tok_per_sec = (log_interval * tokens_per_step) / max(elapsed, 1e-5)
            total_tokens_seen = (step + 1) * tokens_per_step

            print(
                f"[Step {step + 1:06d}/{max_steps}] "
                f"Loss: {avg_loss:.4f} | LR: {lr:.2e} | "
                f"Speed: {tok_per_sec:,.0f} tok/s | "
                f"Total: {total_tokens_seen / 1e6:.1f}M tokens"
            )
            running_loss = 0.0
            start_time = time.time()

        # Live sampling probe (inspect model's English fluency in console)
        if tokenizer is not None and (step + 1) % sample_interval == 0:
            probes = [
                "Once upon a time",
                "The sun is",
                "Hello, my friend!",
            ]
            print("\n" + "=" * 60)
            print(f"[Live Generation Probe @ Step {step + 1}]")
            for p in probes:
                sample_out = generate_sample(model, tokenizer, prompt=p, device=device)
                print(f"  Prompt: '{p}' ->\n    \"{sample_out}\"")
            print("=" * 60 + "\n")

        # Save checkpoint
        if (step + 1) % checkpoint_interval == 0:
            ckpt_mgr.save(
                model=model,
                optimizer=optimizer,
                scheduler=None,
                step=step + 1,
                loss=accum_loss,
                config=model_config.to_dict(),
            )

    # Save final weights
    final_path = ckpt_mgr.save(
        model=model,
        optimizer=optimizer,
        scheduler=None,
        step=max_steps,
        loss=accum_loss,
        config=model_config.to_dict(),
    )
    print(f"[Trainer] Training completed successfully! Final model saved to: {final_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Pretrain Custom 120M LLM")
    parser.add_argument("--model_config", type=str, default="configs/model_120m.json")
    parser.add_argument("--train_config", type=str, default="configs/train_config.json")
    parser.add_argument("--tokenizer_path", type=str, default="tokenizer/tokenizer.json")
    parser.add_argument("--no_resume", action="store_true")
    args = parser.parse_args()

    train(
        model_config_path=args.model_config,
        train_config_path=args.train_config,
        tokenizer_path=args.tokenizer_path,
        resume=not args.no_resume,
    )
