# GPT from scratch

A small **decoder-only Transformer (GPT) implemented from scratch in PyTorch**, trained as a character-level language model on the tiny-shakespeare corpus. Built as a learning exercise following Andrej Karpathy's *"Let's build GPT: from scratch, in code, spelled out"* — token and position embeddings, multi-head causal self-attention, residual connections with LayerNorm, a feed-forward block, the training loop, and an autoregressive sampling loop, all written by hand in one notebook (no `nn.Transformer` shortcut).

## What's here

| File | What it is |
|---|---|
| `gpt.ipynb` | The whole thing — data loading, a character-level tokenizer, the Transformer model, the training loop, and text generation. |
| `input.txt` | The tiny-shakespeare corpus (~1.1 MB of concatenated Shakespeare) used as the training data. |
| `requirements.txt` | `torch`, `ipykernel`. |

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
jupyter lab gpt.ipynb   # then "Run All"
```

Training works on CPU but is much faster on a GPU (the notebook uses `cuda` if available). The final cell samples a few hundred characters of Shakespeare-flavoured text from the trained model.

## Why this repo exists

Re-deriving attention, the residual stream, LayerNorm placement, and the training loop by hand — instead of calling a library — to actually understand how a GPT works end to end.

## Credit

Architecture and walkthrough follow Andrej Karpathy's [*Let's build GPT*](https://www.youtube.com/watch?v=kCc8FmEb1nY) lecture and [nanoGPT](https://github.com/karpathy/nanoGPT). The implementation here is my own, written while working through it.
