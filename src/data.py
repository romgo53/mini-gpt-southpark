import torch
from pathlib import Path



DATA_DIR = Path("data/clean")

train_text = (DATA_DIR / "train.txt").read_text(encoding="utf-8")
val_text = (DATA_DIR / "val.txt").read_text(encoding="utf-8")

def build_vocab(text: str) -> tuple[dict[str, int], dict[int, str]]:
    chars = sorted(set(text))                      # deterministic order
    stoi = {c: i for i, c in enumerate(chars)}
    itos = {i: c for c, i in stoi.items()}
    return stoi, itos

stoi, itos = build_vocab(train_text + val_text)
vocab_size = len(stoi)

def encode(s: str) -> list[int]:
    return [stoi[c] for c in s]

def decode(ids: list[int]) -> str:
    return ''.join([itos[i] for i in ids])

train_data = torch.tensor(encode(train_text),dtype=torch.long)
val_data = torch.tensor(encode(val_text),dtype=torch.long)


def get_batch(split: str, batch_size: int, block_size: int) -> tuple[torch.Tensor, torch.Tensor]:
    data = train_data if split == 'train' else val_data
    ix = torch.randint(len(data) - block_size, (batch_size,))
    x = torch.stack([data[i:i+block_size] for i in ix])
    y = torch.stack([data[i+1:i+block_size+1] for i in ix])
    return x,y
   
