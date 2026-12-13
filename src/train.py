"""Train the GPT on the cleaned South Park scripts.

Run from the repo root:
    python -m src.train --name small
    python -m src.train --name smoke --max-iters 20 --eval-interval 10 --eval-iters 5

Writes runs/<name>/ : log.csv, curves.png, best.pt (lowest val loss), last.pt
Each checkpoint holds the weights, the config and the vocab, so generate.py can
rebuild the model without importing anything from the training setup.
"""
import argparse
import csv
import json
import math
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # write PNGs, no window
import matplotlib.pyplot as plt
import numpy as np
import torch

from src.data import get_batch, itos, vocab_size
from src.model import GPTLanguageModel


@dataclass
class Config:
    # model
    n_embd: int = 128
    n_head: int = 4
    n_layer: int = 4
    block_size: int = 128
    dropout: float = 0.1
    # optimisation
    batch_size: int = 32
    lr: float = 3e-4
    max_iters: int = 5000
    grad_clip: float = 1.0
    # evaluation / logging
    eval_interval: int = 250
    eval_iters: int = 50
    seed: int = 1337


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


@torch.no_grad()
def estimate_loss(model: GPTLanguageModel, cfg: Config, device: str) -> dict[str, float]:
    """Mean loss over cfg.eval_iters random batches per split, with dropout off."""
    model.eval()
    out = {}
    for split in ("train", "val"):
        losses = torch.zeros(cfg.eval_iters)
        for k in range(cfg.eval_iters):
            x, y = get_batch(split, cfg.batch_size, cfg.block_size)
            _, loss = model(x.to(device), y.to(device))
            losses[k] = loss.item()
        out[split] = losses.mean().item()
    model.train()  # back to training mode (dropout on)
    return out


def save_checkpoint(path: Path, model: GPTLanguageModel, cfg: Config, step: int, val_loss: float) -> None:
    torch.save(
        {
            "model": model.state_dict(),
            "config": asdict(cfg),
            "chars": [itos[i] for i in range(vocab_size)],  # id -> char, for generate.py
            "step": step,
            "val_loss": val_loss,
        },
        path,
    )


def plot_curves(rows: list[dict], path: Path) -> None:
    steps = [r["step"] for r in rows]
    plt.figure(figsize=(7, 4.5))
    plt.plot(steps, [r["train_loss"] for r in rows], label="train")
    plt.plot(steps, [r["val_loss"] for r in rows], label="val")
    plt.axhline(math.log(vocab_size), color="gray", linestyle="--", label=f"ln(vocab)={math.log(vocab_size):.2f}")
    plt.xlabel("step")
    plt.ylabel("cross-entropy loss (nats/char)")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def main() -> None:
    defaults = Config()
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default=time.strftime("run-%Y%m%d-%H%M%S"))
    for field, value in asdict(defaults).items():
        ap.add_argument(f"--{field.replace('_', '-')}", type=type(value), default=value)
    args = vars(ap.parse_args())
    name = args.pop("name")
    cfg = Config(**args)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    set_seed(cfg.seed)

    run_dir = Path("runs") / name
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(json.dumps(asdict(cfg), indent=1))

    model = GPTLanguageModel(
        vocab_size=vocab_size,
        n_embd=cfg.n_embd,
        block_size=cfg.block_size,
        n_layer=cfg.n_layer,
        n_head=cfg.n_head,
        dropout=cfg.dropout,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"run={name} device={device} params={n_params:,} vocab={vocab_size} baseline ln(V)={math.log(vocab_size):.3f}")
    print(asdict(cfg))

    rows: list[dict] = []
    best_val = float("inf")
    t0 = time.time()
    t_last = t0

    model.train()
    for step in range(cfg.max_iters + 1):
        # Evaluate at step 0 (untrained baseline), every eval_interval, and at the end.
        if step % cfg.eval_interval == 0 or step == cfg.max_iters:
            train_time = time.time() - t_last  # time spent on training steps only (excludes eval)
            per_step = train_time / (cfg.eval_interval if step else 1) * 1000
            losses = estimate_loss(model, cfg, device)
            now = time.time()
            print(
                f"step {step:5d} | train {losses['train']:.4f} | val {losses['val']:.4f} "
                f"| {now - t0:6.0f}s elapsed | ~{per_step:.0f} ms/step"
            )
            rows.append({"step": step, "train_loss": losses["train"], "val_loss": losses["val"], "elapsed_s": round(now - t0, 1)})
            with open(run_dir / "log.csv", "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0]))
                w.writeheader()
                w.writerows(rows)
            if losses["val"] < best_val:
                best_val = losses["val"]
                save_checkpoint(run_dir / "best.pt", model, cfg, step, best_val)
            save_checkpoint(run_dir / "last.pt", model, cfg, step, losses["val"])
            t_last = time.time()

        if step == cfg.max_iters:
            break

        x, y = get_batch("train", cfg.batch_size, cfg.block_size)
        _, loss = model(x.to(device), y.to(device))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        optimizer.step()

    plot_curves(rows, run_dir / "curves.png")
    print(f"done. best val {best_val:.4f} (baseline {math.log(vocab_size):.3f}). saved to {run_dir}/")


if __name__ == "__main__":
    main()
