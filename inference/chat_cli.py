import os
import sys
import argparse
import torch
from tokenizer import TokenizerWrapper
from model import ModelConfig, LlamaForCausalLM
from .generate import load_model_and_tokenizer, generate


def run_chat_loop(
    checkpoint_path: str,
    tokenizer_path: str = "tokenizer/tokenizer.json",
    temperature: float = 0.7,
    top_p: float = 0.9,
    max_new_tokens: int = 200,
):
    print("=" * 60)
    print("  Custom 120M LLM - Interactive Terminal Chat")
    print("  Type '/exit' to quit, '/clear' to reset chat history.")
    print("=" * 60)

    model, tokenizer, device = load_model_and_tokenizer(checkpoint_path, tokenizer_path)
    messages = []

    # Optional system prompt
    messages.append({
        "role": "system",
        "content": "You are a friendly, helpful, and concise conversational assistant.",
    })

    while True:
        try:
            user_input = input("\nYou: ").strip()
            if not user_input:
                continue
            if user_input.lower() in ("/exit", "/quit"):
                print("\nGoodbye!")
                break
            if user_input.lower() == "/clear":
                messages = [messages[0]]  # keep system prompt
                print("[Chat] Memory cleared.")
                continue

            messages.append({"role": "user", "content": user_input})
            formatted_prompt = tokenizer.format_chat_prompt(messages, add_generation_prompt=True)

            print("Assistant: ", end="", flush=True)
            response_tokens = []
            for piece in generate(
                model=model,
                tokenizer=tokenizer,
                prompt=formatted_prompt,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
                device=device,
                stream=True,
            ):
                sys.stdout.write(piece)
                sys.stdout.flush()
                response_tokens.append(piece)

            full_response = "".join(response_tokens).strip()
            print()
            messages.append({"role": "assistant", "content": full_response})

        except KeyboardInterrupt:
            print("\nExiting chat session.")
            break


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Interactive Chat CLI")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to conversational model checkpoint (.pt)")
    parser.add_argument("--tokenizer_path", type=str, default="tokenizer/tokenizer.json")
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top_p", type=float, default=0.9)
    parser.add_argument("--max_tokens", type=int, default=200)
    args = parser.parse_args()

    run_chat_loop(
        checkpoint_path=args.checkpoint,
        tokenizer_path=args.tokenizer_path,
        temperature=args.temperature,
        top_p=args.top_p,
        max_new_tokens=args.max_tokens,
    )
