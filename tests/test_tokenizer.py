import os
import unittest
from tokenizer import train_tokenizer_from_iterator, TokenizerWrapper, SPECIAL_TOKENS


class TestTokenizer(unittest.TestCase):
    def setUp(self):
        self.test_dir = "tests/temp_tokenizer"
        self.test_path = os.path.join(self.test_dir, "tokenizer.json")
        os.makedirs(self.test_dir, exist_ok=True)

        sample_corpus = [
            "The quick brown fox jumps over the lazy dog.",
            "Once upon a time in a small village, there lived a kind girl named Alice.",
            "Artificial intelligence is transforming how we interact with technology.",
            "Casual conversations require natural English phrasing and clear grammar.",
            "Hello! How are you doing today? I am doing great, thank you!",
        ] * 50

        # Train miniature tokenizer
        train_tokenizer_from_iterator(
            sample_corpus,
            vocab_size=500,
            save_path=self.test_path,
            special_tokens=SPECIAL_TOKENS,
        )
        self.wrapper = TokenizerWrapper(self.test_path)

    def tearDown(self):
        if os.path.exists(self.test_path):
            os.remove(self.test_path)
        if os.path.exists(self.test_dir):
            os.rmdir(self.test_dir)

    def test_encode_decode(self):
        text = "Hello! How are you doing today?"
        tokens = self.wrapper.encode(text)
        decoded = self.wrapper.decode(tokens)
        self.assertEqual(decoded, text)

    def test_chat_formatting(self):
        messages = [
            {"role": "user", "content": "Hello!"},
            {"role": "assistant", "content": "Hi there!"},
        ]
        formatted = self.wrapper.format_chat_prompt(messages)
        self.assertIn("<|im_start|>user\nHello!\n<|im_end|>", formatted)
        self.assertIn("<|im_start|>assistant\nHi there!\n<|im_end|>", formatted)
        self.assertTrue(formatted.endswith("<|im_start|>assistant\n"))


if __name__ == "__main__":
    unittest.main()
