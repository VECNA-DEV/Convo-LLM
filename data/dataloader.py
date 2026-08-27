import os
import glob
import random
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from typing import List, Optional, Tuple


class MemmapDataset(Dataset):
    """
    Ultra-fast memory-mapped Dataset for tokenized binary data.
    Reads uint16 tokens directly from disk without loading entire dataset into RAM.
    """

    def __init__(self, bin_path: str, seq_len: int = 1024):
        self.bin_path = bin_path
        self.seq_len = seq_len

        if not os.path.exists(bin_path):
            raise FileNotFoundError(f"Binary shard not found at: {bin_path}")

        # Open memory-mapped array in read-only mode
        self.data = np.memmap(bin_path, dtype=np.uint16, mode="r")
        self.total_tokens = len(self.data)
        # Total number of complete sequence chunks we can sample
        self.num_chunks = max(0, (self.total_tokens - 1) // self.seq_len)

    def __len__(self) -> int:
        return self.num_chunks

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        start = idx * self.seq_len
        end = start + self.seq_len + 1
        chunk = self.data[start:end].astype(np.int64)

        # Autoregressive next-token prediction
        input_ids = torch.from_numpy(chunk[:-1])
        targets = torch.from_numpy(chunk[1:])

        return input_ids, targets


class MultiShardDataLoader:
    """
    DataLoader that dynamically rotates and streams across multiple binary shards (.bin files).
    Ideal for large pre-training runs distributed across disk shards.
    """

    def __init__(
        self,
        shard_dir: str,
        split: str = "train",
        seq_len: int = 1024,
        batch_size: int = 32,
        shuffle: bool = True,
        num_workers: int = 0,
        drop_last: bool = True,
    ):
        self.shard_dir = shard_dir
        self.split = split
        self.seq_len = seq_len
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.num_workers = num_workers
        self.drop_last = drop_last

        pattern = os.path.join(shard_dir, f"{split}_*.bin")
        self.shard_files = sorted(glob.glob(pattern))

        # Fallback to single file if shards aren't partitioned
        if not self.shard_files:
            single_file = os.path.join(shard_dir, f"{split}.bin")
            if os.path.exists(single_file):
                self.shard_files = [single_file]

        if not self.shard_files:
            raise FileNotFoundError(f"No binary data files found matching '{pattern}' or '{split}.bin'")

        self.current_shard_idx = 0
        self._load_current_shard()

    def _load_current_shard(self):
        shard_path = self.shard_files[self.current_shard_idx]
        dataset = MemmapDataset(shard_path, seq_len=self.seq_len)
        self.loader = DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=self.shuffle,
            num_workers=self.num_workers,
            pin_memory=torch.cuda.is_available(),
            drop_last=self.drop_last,
        )
        self.iterator = iter(self.loader)

    def get_batch(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """Fetch next batch, automatically rolling over shards when exhausted."""
        try:
            input_ids, targets = next(self.iterator)
        except StopIteration:
            # Advance to next shard
            self.current_shard_idx = (self.current_shard_idx + 1) % len(self.shard_files)
            self._load_current_shard()
            input_ids, targets = next(self.iterator)

        return input_ids, targets
