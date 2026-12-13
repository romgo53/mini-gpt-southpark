"""Generate South Park-style dialogue from a trained checkpoint.

Run from the repo root:
    python -m src.generate --ckpt runs/first/best.pt --character CARTMAN
    python -m src.generate --ckpt runs/first/best.pt --temperature 0.5 --top-k 20 -n 3
    python -m src.generate --ckpt runs/first/best.pt --temperature 1.0 --top-p 0.9 --seed 1

Sampling order: logits / temperature -> top-k filter -> top-p (nucleus) filter -> sample.
temperature 0 means greedy (argmax).
"""
import argparse
from pathlib import Path

import torch
import torch.nn.functional as F

from src.model import GPTLanguageModel


def load_model(path: str) -> tuple[GPTLanguageModel, dict[str, int], list[str]]:
    """Rebuild the model and vocab from a checkpoint written by train.py."""
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    cfg, chars = ckpt["config"], ckpt["chars"]
    model = GPTLanguageModel(
        vocab_size=len(chars),
        n_embd=cfg["n_embd"],
        block_size=cfg["block_size"],
        n_layer=cfg["n_layer"],
        n_head=cfg["n_head"],
        dropout=cfg["dropout"],
    )
    model.load_state_dict(ckpt["model"])
    model.eval()
    stoi = {c: i for i, c in enumerate(chars)}
    return model, stoi, chars


def filter_logits(logits: torch.Tensor, top_k: int | None, top_p: float | None) -> torch.Tensor:
    """Set logits outside the top-k / nucleus to -inf. logits: (B, V)."""
    if top_k is not None and top_k > 0:
        k = min(top_k, logits.size(-1))
        kth_value = torch.topk(logits, k).values[..., -1:]  # (B, 1)
        logits = logits.masked_fill(logits < kth_value, float("-inf"))
    if top_p is not None and top_p < 1.0:
        sorted_logits, sorted_idx = torch.sort(logits, descending=True)
        probs = F.softmax(sorted_logits, dim=-1)
        # Drop a token if the probability mass *before* it already exceeds top_p.
        # This always keeps the top token and the one that crosses the threshold.
        drop = probs.cumsum(dim=-1) - probs > top_p
        sorted_logits = sorted_logits.masked_fill(drop, float("-inf"))
        logits = torch.full_like(logits, float("-inf")).scatter(-1, sorted_idx, sorted_logits)
    return logits


@torch.no_grad()
def sample(
    model: GPTLanguageModel,
    idx: torch.Tensor,
    max_new_tokens: int,
    temperature: float = 1.0,
    top_k: int | None = None,
    top_p: float | None = None,
) -> torch.Tensor:
    """Autoregressively extend idx (B, T) by max_new_tokens tokens."""
    for _ in range(max_new_tokens):
        idx_cond = idx[:, -model.block_size :]  # context window
        logits, _ = model(idx_cond)
        logits = logits[:, -1, :]  # (B, V): next-token logits only
        if temperature == 0:
            idx_next = logits.argmax(dim=-1, keepdim=True)  # greedy
        else:
            logits = filter_logits(logits / temperature, top_k, top_p)
            probs = F.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)
        idx = torch.cat((idx, idx_next), dim=1)
    return idx


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True, help="e.g. runs/first/best.pt")
    ap.add_argument("--character", help="start with this speaker, e.g. CARTMAN (prompt becomes 'CARTMAN:')")
    ap.add_argument("--prompt", help="raw prompt text (overrides --character)")
    ap.add_argument("--max-new-tokens", type=int, default=500)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top-k", type=int, default=None)
    ap.add_argument("--top-p", type=float, default=None)
    ap.add_argument("-n", "--num-samples", type=int, default=1)
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--out", help="also append samples (with their settings) to this file")
    args = ap.parse_args()

    model, stoi, chars = load_model(args.ckpt)
    torch.manual_seed(args.seed)

    if args.prompt is not None:
        prompt = args.prompt.replace("\\n", "\n")
    elif args.character:
        prompt = args.character.upper().rstrip(":") + ":"
    else:
        prompt = "---\n"  # a scene break, as in the training data
    unknown = sorted({c for c in prompt if c not in stoi})
    if unknown:
        raise SystemExit(f"prompt has characters not in the vocab: {unknown!r}")

    settings = f"ckpt={args.ckpt} temperature={args.temperature} top_k={args.top_k} top_p={args.top_p} seed={args.seed}"
    print(f"# {settings}\n")
    blocks = [f"# {settings}"]
    for s in range(args.num_samples):
        idx = torch.tensor([[stoi[c] for c in prompt]], dtype=torch.long)
        out = sample(model, idx, args.max_new_tokens, args.temperature, args.top_k, args.top_p)
        text = "".join(chars[i] for i in out[0].tolist())
        print(f"--- sample {s + 1} ---\n{text}\n")
        blocks.append(f"--- sample {s + 1} ---\n{text}")
    if args.out:
        with open(Path(args.out), "a", encoding="utf-8") as f:
            f.write("\n".join(blocks) + "\n\n")


if __name__ == "__main__":
    main()
