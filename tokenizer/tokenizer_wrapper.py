import os
from typing import List, Dict, Union, Optional
from tokenizers import Tokenizer


class TokenizerWrapper:
    """
    Wrapper around Hugging Face tokenizers Tokenizer object with convenient
    helpers for LLM encoding, decoding, special token lookups, and chat formatting.
    """

    def __init__(self, tokenizer_path: str = "tokenizer/tokenizer.json"):
        if not os.path.exists(tokenizer_path):
            raise FileNotFoundError(
                f"Tokenizer file not found at '{tokenizer_path}'. "
                f"Please run 'python tokenizer/train_tokenizer.py' first."
            )
        self.tokenizer = Tokenizer.from_file(tokenizer_path)
        self.tokenizer_path = tokenizer_path

        # Special token IDs
        self.eos_id = self.tokenizer.token_to_id("<|endoftext|>")
        self.pad_id = self.tokenizer.token_to_id("<|pad|>")
        self.im_start_id = self.tokenizer.token_to_id("<|im_start|>")
        self.im_end_id = self.tokenizer.token_to_id("<|im_end|>")
        self.bos_id = self.eos_id  # Use <|endoftext|> as BOS if needed

    @property
    def vocab_size(self) -> int:
        return self.tokenizer.get_vocab_size()

    def encode(self, text: str, add_special_tokens: bool = False) -> List[int]:
        """Encode a string into a list of token IDs."""
        encoding = self.tokenizer.encode(text)
        ids = encoding.ids
        if add_special_tokens and self.bos_id is not None:
            ids = [self.bos_id] + ids
        return ids

    def decode(self, token_ids: List[int], skip_special_tokens: bool = False) -> str:
        """Decode a list of token IDs into a string."""
        return self.tokenizer.decode(token_ids, skip_special_tokens=skip_special_tokens)

    def format_chat_prompt(self, messages: List[Dict[str, str]], add_generation_prompt: bool = True) -> str:
        """
        Format a list of chat messages into standard ChatML template:
        <|im_start|>user
        Hello!
        <|im_end|>
        <|im_start|>assistant
        Hi! How can I help you?
        <|im_end|>
        """
        formatted = ""
        for msg in messages:
            role = msg.get("role", "user")
            content = msg.get("content", "")
            formatted += f"<|im_start|>{role}\n{content}\n<|im_end|>\n"

        if add_generation_prompt:
            formatted += "<|im_start|>assistant\n"

        return formatted

    def encode_chat(self, messages: List[Dict[str, str]], add_generation_prompt: bool = True) -> List[int]:
        """Format and tokenize a conversation history."""
        prompt = self.format_chat_prompt(messages, add_generation_prompt=add_generation_prompt)
        return self.encode(prompt)
