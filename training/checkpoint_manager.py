import os
import glob
import re
import torch
from typing import Optional, Tuple, Dict, Any


class CheckpointManager:
    """
    Manages saving, loading, and automatic resumption of training checkpoints.
    """

    def __init__(self, save_dir: str = "checkpoints", max_to_keep: int = 5):
        self.save_dir = save_dir
        self.max_to_keep = max_to_keep
        os.makedirs(save_dir, exist_ok=True)

    def save(
        self,
        model: torch.nn.Module,
        optimizer: Optional[torch.optim.Optimizer],
        scheduler: Optional[Any],
        step: int,
        loss: float,
        config: Dict[str, Any],
        is_best: bool = False,
    ) -> str:
        """Save a training checkpoint."""
        checkpoint_name = f"checkpoint_step_{step:07d}.pt"
        checkpoint_path = os.path.join(self.save_dir, checkpoint_name)

        # Handle DDP unwrap if model is wrapped in DistributedDataParallel
        raw_model = model.module if hasattr(model, "module") else model

        payload = {
            "step": step,
            "loss": loss,
            "model_state_dict": raw_model.state_dict(),
            "config": config,
        }
        if optimizer is not None:
            payload["optimizer_state_dict"] = optimizer.state_dict()
        if scheduler is not None:
            payload["scheduler_state_dict"] = scheduler.state_dict()

        torch.save(payload, checkpoint_path)
        print(f"[Checkpoint] Saved step {step} checkpoint to: {checkpoint_path} (Loss: {loss:.4f})")

        # Update latest symlink / file
        latest_path = os.path.join(self.save_dir, "latest_checkpoint.pt")
        torch.save(payload, latest_path)

        if is_best:
            best_path = os.path.join(self.save_dir, "best_model.pt")
            torch.save(payload, best_path)
            print(f"[Checkpoint] Saved new best model checkpoint to: {best_path}")

        self._cleanup_old_checkpoints()
        return checkpoint_path

    def _cleanup_old_checkpoints(self):
        """Keep only the N most recent checkpoints to conserve disk space."""
        files = glob.glob(os.path.join(self.save_dir, "checkpoint_step_*.pt"))
        if len(files) <= self.max_to_keep:
            return

        # Sort by step number
        def extract_step(path):
            match = re.search(r"checkpoint_step_(\d+)\.pt", path)
            return int(match.group(1)) if match else 0

        sorted_files = sorted(files, key=extract_step)
        to_delete = sorted_files[: -self.max_to_keep]
        for f in to_delete:
            try:
                os.remove(f)
                print(f"[Checkpoint] Cleaned up older checkpoint: {f}")
            except Exception as e:
                print(f"[Checkpoint] Warning: Could not delete {f}: {e}")

    def load_latest(
        self,
        model: torch.nn.Module,
        optimizer: Optional[torch.optim.Optimizer] = None,
        scheduler: Optional[Any] = None,
        device: torch.device = torch.device("cpu"),
    ) -> Tuple[int, float]:
        """
        Scan save_dir for the latest checkpoint and restore model/optimizer states.
        Returns (start_step, last_loss).
        """
        latest_path = os.path.join(self.save_dir, "latest_checkpoint.pt")
        if not os.path.exists(latest_path):
            files = glob.glob(os.path.join(self.save_dir, "checkpoint_step_*.pt"))
            if not files:
                print(f"[Checkpoint] No existing checkpoints found in {self.save_dir}. Starting from scratch.")
                return 0, float("inf")

            def extract_step(path):
                match = re.search(r"checkpoint_step_(\d+)\.pt", path)
                return int(match.group(1)) if match else 0

            latest_path = sorted(files, key=extract_step)[-1]

        print(f"[Checkpoint] Resuming from checkpoint: {latest_path}")
        checkpoint = torch.load(latest_path, map_location=device)

        raw_model = model.module if hasattr(model, "module") else model
        raw_model.load_state_dict(checkpoint["model_state_dict"])

        if optimizer is not None and "optimizer_state_dict" in checkpoint:
            optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

        if scheduler is not None and "scheduler_state_dict" in checkpoint:
            scheduler.load_state_dict(checkpoint["scheduler_state_dict"])

        start_step = checkpoint.get("step", 0)
        loss = checkpoint.get("loss", float("inf"))
        print(f"[Checkpoint] Successfully restored state at step {start_step} (Loss: {loss:.4f})")
        return start_step, loss
