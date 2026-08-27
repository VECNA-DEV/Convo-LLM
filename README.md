# Custom Conversational LLM (120M Parameters)

A complete, production-ready implementation of a modern **120M Parameter LLaMA-style Decoder-Only Transformer** built from scratch in PyTorch, designed for pretraining and conversational alignment on Kaggle GPUs (2x T4 30GB VRAM).

---

## 🏛️ Model Architecture

| Component | Specification | Description |
| :--- | :--- | :--- |
| **Parameters** | **~113.3 Million** | Optimal size for rapid convergence & fluent English |
| **Hidden Dimension ($d_{model}$)** | **768** | Width of transformer layers |
| **Layers** | **16** | Deep transformer stack |
| **Query Attention Heads** | **12** | Head dimension: 64 ($12 \times 64 = 768$) |
| **KV Attention Heads** | **4 (GQA)** | 3:1 Grouped Query Attention (cuts KV cache memory by 66%) |
| **MLP Intermediate Dim** | **2048** | SwiGLU non-linear gating |
| **Context Window** | **1024 tokens** | Sequence length |
| **Vocabulary** | **16,384 tokens** | Custom Byte-Pair Encoding (BPE) |
| **Positional Embedding** | **RoPE** | Rotary Position Embeddings with precomputed cache |
| **Normalization** | **RMSNorm** | Root Mean Square Pre-Normalization ($\epsilon = 1\text{e-}5$) |
| **Attention Kernel** | **FlashAttention** | PyTorch native `F.scaled_dot_product_attention` |

---

## 📂 Project Structure

```text
LLM-V1/
├── configs/
│   ├── model_120m.json          # 120M architecture hyperparameters
│   └── train_config.json        # Training hyperparameters, LR schedule, batch size
├── tokenizer/
│   ├── train_tokenizer.py       # Custom 16k BPE tokenizer trainer
│   ├── tokenizer_wrapper.py     # Tokenizer helper with ChatML formatting
│   └── tokenizer.json           # Trained vocabulary
├── model/
│   ├── config.py                # ModelConfig dataclass
│   ├── rmsnorm.py               # RMSNorm implementation
│   ├── rope.py                  # Rotary Positional Embeddings
│   ├── attention.py             # Grouped Query Attention (GQA)
│   ├── mlp.py                   # SwiGLU Feed-Forward Network
│   ├── block.py                 # Transformer Block (Pre-norm + Residual)
│   ├── model.py                 # Full LlamaForCausalLM model
│   └── kv_cache.py              # Key-Value cache manager for inference
├── data/
│   ├── prepare_data.py          # Downloads & tokenizes datasets into uint16 .bin shards
│   └── dataloader.py            # Memory-mapped ultra-fast DataLoader
├── training/
│   ├── train_pretrain.py        # Pre-training loop (AMP FP16, Cosine LR, Live probes)
│   ├── train_sft.py             # Supervised Fine-Tuning (ChatML alignment)
│   └── checkpoint_manager.py    # Auto-resume and checkpoint management
├── inference/
│   ├── sampler.py               # Temperature, top-k, top-p nucleus sampling
│   ├── generate.py              # Single prompt completion with KV-cache streaming
│   └── chat_cli.py              # Interactive multi-turn terminal chat
├── tests/
│   ├── test_model.py            # Architecture unit tests (forward, backward, KV-cache)
│   └── test_tokenizer.py        # Tokenizer encode/decode verification
├── kaggle/
│   ├── kaggle_train.ipynb       # One-click Kaggle training notebook
│   └── kaggle_train.py          # Kaggle runner script
└── requirements.txt             # Python dependencies
```

---

## 🚀 Quickstart & Verification

### 1. Run Unit Tests (Local Verification)
Verify that the model architecture, parameter count, gradients, and tokenizer operate flawlessly:
```bash
python -m unittest tests/test_model.py
python -m unittest tests/test_tokenizer.py
```

---

## ⚡ Training on Kaggle (Step-by-Step)

### Step 1: Create a Kaggle Notebook
1. Go to [Kaggle](https://www.kaggle.com/) and create a new **Notebook**.
2. Under **Notebook Options** (right sidebar):
   * **Accelerator:** Select **GPU T4 x2** (or GPU P100).
   * **Internet:** Set to **ON**.

### Step 2: Upload or Clone the Code
Upload the repository files or use the ready-to-run notebook in [`kaggle/kaggle_train.ipynb`](file:///c:/Users/hp/Desktop/test/Test/LLM-V1/kaggle/kaggle_train.ipynb).

### Step 3: Run the 4 Pipeline Stages
1. **Train Tokenizer:**
   ```bash
   python tokenizer/train_tokenizer.py --vocab_size 16384
   ```
2. **Build Dataset Binary Shards:**
   ```bash
   python data/prepare_data.py --max_tokens 300000000 --tokens_per_shard 25000000
   ```
3. **Launch Pretraining:**
   ```bash
   python training/train_pretrain.py
   ```
   *Live English Probes will print to the console every 500 steps so you can watch your model learn to speak English in real-time!*
4. **Run Chat Alignment (SFT):**
   ```bash
   python training/train_sft.py --base_checkpoint checkpoints/latest_checkpoint.pt
   ```

---

## 💬 Chatting with Your Trained Model

Once training is complete, download `conversational_llm_120m.pt` (or `latest_checkpoint.pt`) and chat interactively right in your terminal:

```bash
python -m inference.chat_cli --checkpoint checkpoints_sft/conversational_llm_120m.pt
```

**Example Chat Session:**
```text
============================================================
  Custom 120M LLM - Interactive Terminal Chat
  Type '/exit' to quit, '/clear' to reset chat history.
============================================================

You: Hello! Who are you?
Assistant: Hello! I am a custom conversational language model. How can I help you today?

You: Can you tell me something interesting about the stars?
Assistant: The light from some stars takes millions of years to reach our eyes on Earth. When you look at the night sky, you are looking back in time!
```
