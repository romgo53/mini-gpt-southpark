# Phase 1 Checkpoint: Small GPT on South Park scripts

## Setup
- [x] Repo scaffold (CLAUDE.md, README, CHECKPOINT, .gitignore, requirements, folders)
- [x] Install PyTorch (CPU) and verify (`.venv`, torch 2.14.1+cpu)
- [x] Scripts placed in `data/` (2 CSVs: Episodes, Lines)

## Data
- [x] Inspect raw scripts, agree on cleaning plan
- [x] `src/clean.py` -> normalized `SPEAKER: text` lines, scene breaks marked
- [x] Split by episode into train/val (278/31 episodes, seed 1337, zero overlap; 5.33M / 0.59M chars; vocab 88, ln(V) = 4.477)

## Model (written by me)
- [x] Char tokenizer (`src/data.py`, vocab 88)
- [x] Single attention head + causal mask
- [x] Multi-head attention
- [x] Transformer block (MLP, residuals, LayerNorm)
- [x] Full GPT (tok + pos embeddings, lm head) -- init loss 4.51 vs ln(88)=4.477, overfits one batch to 0.002, causal at model level

## Training
- [x] `src/train.py`: AdamW, seeds, train/val loss logging, checkpoints (~0.65 s/step on CPU)
- [x] Untrained baseline ~ ln(vocab) confirmed (step 0 val 4.417 vs ln(88)=4.477)
- [ ] Val loss clearly below baseline, curves saved in `runs/` -- 1000-step run `first`: val 1.730 (still falling); need the longer run for the README

## Generation
- [x] `src/generate.py`: temperature, top-k/top-p, character prompt (filters unit-tested; works on `runs/first/best.pt`)
- [ ] Samples at >= 3 temperature/top-k settings saved in README

## Stretch
- [ ] Small BPE tokenizer and comparison vs char-level

## Definition of done
- [ ] 1. I wrote the model myself
- [ ] 2. Val loss < baseline, curves saved
- [ ] 3. Generate script loads checkpoint
- [ ] 4. Samples across >= 3 settings in README
- [ ] 5. Note: causal mask, sqrt(d_k), temp 0.2 vs 1.5, split by episode
- [ ] 6. README write-up (built, results, surprises, changes)

