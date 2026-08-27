import os
import sys
import argparse
import torch
from typing import Generator, Union
from model import ModelConfig, LlamaForCausalLM, KVCache
from tokenizer import TokenizerWrapper
from .sampler import sample_next_token


@torch.no_grad()
def generate(
    model: LlamaForCausalLM,
    tokenizer: TokenizerWrapper,
    prompt: str,
    max_new_tokens: int = 150,
    temperature: float = 0.7,
    top_k: int = 40,
    top_p: float = 0.9,
    repetition_penalty: float = 1.1,
    device: torch.device = torch.device("cpu"),
    stream: bool = False,
) -> Union[str, Generator[str, None, None]]:
    """
    Generate text autoregressively using Key-Value Cache for fast token-by-token decoding.
    """
    model.eval()
    prompt_tokens = tokenizer.encode(prompt)
    if not prompt_tokens:
        prompt_tokens = [tokenizer.eos_id or 0]

    # Pre-allocate KV cache for batch_size=1
    kv_cache = KVCache(
        n_layers=model.config.n_layers,
        max_batch_size=1,
        max_seq_len=model.config.max_seq_len,
        n_kv_heads=model.config.n_kv_heads,
        head_dim=model.config.head_dim,
        device=device,
        dtype=torch.float32 if device.type == "cpu" else torch.float16,
    )

    # 1. Prefill phase: Process full prompt in one pass
    input_ids = torch.tensor([prompt_tokens], dtype=torch.long, device=device)
    logits, _ = model(input_ids, kv_cache=kv_cache, start_pos=0)

    # Sample first new token from last prompt position
    last_logits = logits[0, -1, :]
    generated_tokens = list(prompt_tokens)
    next_token = sample_next_token(
        last_logits,
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        repetition_penalty=repetition_penalty,
        generated_tokens=generated_tokens,
    )

    generated_tokens.append(next_token)
    cur_pos = len(prompt_tokens)

    def token_generator():
        nonlocal next_token, cur_pos
        first_piece = tokenizer.decode([next_token])
        yield first_piece

        for _ in range(max_new_tokens - 1):
            if next_token in (tokenizer.eos_id, tokenizer.im_end_id):
                break
            if cur_pos >= model.config.max_seq_len - 1:
                break

            # 2. Decode phase: Single token pass with KV-cache
            step_input = torch.tensor([[next_token]], dtype=torch.long, device=device)
            step_logits, _ = model(step_input, kv_cache=kv_cache, start_pos=cur_pos)

            next_token = sample_next_token(
                step_logits[0, 0, :],
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                repetition_penalty=repetition_penalty,
                generated_tokens=generated_tokens,
            )
            generated_tokens.append(next_token)
            cur_pos += 1

            token_piece = tokenizer.decode([next_token])
            yield token_piece

    if stream:
        return token_generator()
    else:
        text_pieces = [tokenizer.decode([next_token])]
        for piece in token_generator():
            text_pieces.append(piece)
        return "".join(text_pieces)


def load_model_and_tokenizer(
    checkpoint_path: str,
    tokenizer_path: str = "tokenizer/tokenizer.json",
    device: Optional[torch.device] = None,
):
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    checkpoint = torch.load(checkpoint_path, map_location=device)
    config_dict = checkpoint.get("config", {})
    if not config_dict:
        config_path = "configs/model_120m.json"
        config = ModelConfig.from_json(config_path)
    else:
        config = ModelConfig(**config_dict)

    model = LlamaForCausalLM(config).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    tokenizer = TokenizerWrapper(tokenizer_path)
    return model, tokenizer, device


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate text from model checkpoint")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to .pt checkpoint file")
    parser.add_argument("--tokenizer_path", type=str, default="tokenizer/tokenizer.json")
    parser.add_argument("--prompt", type=str, default="Once upon a time in a faraway galaxy,")
    parser.add_argument("--max_tokens", type=int, default=100)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top_p", type=float, default=0.9)
    args = parser.parse_args()

    model, tokenizer, device = load_model_and_tokenizer(args.checkpoint, args.tokenizer_path)
    print(f"\n--- Prompt: {args.prompt} ---\n")
    print(args.prompt, end="", flush=True)
    for piece in generate(
        model,
        tokenizer,
        prompt=args.prompt,
        max_new_tokens=args.max_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        device=device,
        stream=True,
    ):
        sys.stdout.write(piece)
        sys.stdout.flush()
    print("\n")
