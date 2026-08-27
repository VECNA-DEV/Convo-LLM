import unittest
import torch
from model import ModelConfig, LlamaForCausalLM, KVCache


class TestModelArchitecture(unittest.TestCase):
    def setUp(self):
        self.config = ModelConfig(
            vocab_size=16384,
            dim=768,
            n_layers=16,
            n_heads=12,
            n_kv_heads=4,
            hidden_dim=2048,
            max_seq_len=1024,
            norm_eps=1e-5,
            rope_theta=10000.0,
            tie_word_embeddings=True,
        )
        self.model = LlamaForCausalLM(self.config)

    def test_parameter_count(self):
        total_params = self.model.get_num_params()
        print(f"\n[Test] Total parameters: {total_params:,} (~{total_params / 1e6:.1f}M)")
        # For 120M target, should be roughly between 110M and 135M
        self.assertTrue(100_000_000 <= total_params <= 140_000_000)

    def test_forward_pass_and_loss(self):
        batch_size = 2
        seq_len = 16
        input_ids = torch.randint(0, self.config.vocab_size, (batch_size, seq_len))
        targets = torch.randint(0, self.config.vocab_size, (batch_size, seq_len))

        logits, loss = self.model(input_ids, targets=targets)
        self.assertEqual(logits.shape, (batch_size, seq_len, self.config.vocab_size))
        self.assertIsNotNone(loss)
        self.assertTrue(loss.item() > 0.0)

        # Test backward pass
        loss.backward()
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                self.assertIsNotNone(param.grad, f"Gradient missing for {name}")

    def test_kv_cache_generation(self):
        batch_size = 1
        seq_len = 8
        kv_cache = KVCache(
            n_layers=self.config.n_layers,
            max_batch_size=batch_size,
            max_seq_len=32,
            n_kv_heads=self.config.n_kv_heads,
            head_dim=self.config.head_dim,
            device=torch.device("cpu"),
        )

        # Prefill prompt
        prompt_ids = torch.randint(0, self.config.vocab_size, (batch_size, seq_len))
        logits_prefill, _ = self.model(prompt_ids, kv_cache=kv_cache, start_pos=0)
        self.assertEqual(logits_prefill.shape, (batch_size, seq_len, self.config.vocab_size))

        # Single step decode
        next_token = torch.tensor([[100]])
        logits_step, _ = self.model(next_token, kv_cache=kv_cache, start_pos=seq_len)
        self.assertEqual(logits_step.shape, (batch_size, 1, self.config.vocab_size))


if __name__ == "__main__":
    unittest.main()
