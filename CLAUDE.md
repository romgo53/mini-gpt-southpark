# mini-gpt-southpark (Phase 1 of AI Engineer roadmap)

Small GPT built from scratch in PyTorch, trained on South Park scripts the user provides locally in `data/` (never committed, never downloaded by Claude). Personal learning use only.

## Working agreement
- **The user writes the core model code** (`src/model.py`: attention, blocks, GPT). Claude acts as mentor: explain, review, flag bugs, ask questions. Do NOT write model.py unless asked.
- Claude may write boilerplate: data cleaning, plotting, CLI args, scaffolding.
- Explain the *why* briefly. User has strong math; skip basics, not transformer details.
- Small, runnable steps. After each: say what to run and what result to expect.
- Track progress in `CHECKPOINT.md`. Clarity over cleverness; don't over-engineer.

## Spec
- Format: `CARTMAN: Screw you guys, I'm going home.` one utterance per line, scene breaks marked.
- Tokenizers: char-level first; stretch: small BPE, compare.
- Model: decoder-only transformer (tok+pos emb, causal MHA, MLP, residuals, LayerNorm).
- Training: AdamW, train/val split **by episode**, log train/val loss, checkpoints, fixed seeds.
- Generation: `src/generate.py` with temperature, top-k/top-p, optional character prompt.

## Layout
- `data/` raw + cleaned text (gitignored), `src/` code, `runs/` checkpoints/curves (gitignored)

## Environment
- Windows 11, Python 3.10, i7-1165G7 (4 cores), 15.6 GB RAM, Intel Iris Xe only (no CUDA) -> train on CPU; keep models small.
