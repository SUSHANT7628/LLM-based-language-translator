# LLM-Based Language Translator — Text Diffusion for English → Hindi NMT

A self-built **generative text diffusion model** for **English → Hindi neural machine
translation**. Instead of generating the translation one word at a time (autoregressive),
the model starts from random noise in embedding space and iteratively denoises the
**whole Hindi sentence in parallel**, conditioned on the English source through
**cross-attention**.

## Highlights

- **Architecture:** Transformer denoiser with cross-attention conditioning on the
  English sentence, trained with a diffusion (noise-prediction) objective.
- **Data:** 80K-sentence English–Hindi parallel corpus.
- **Debugging:** fixed a critical inference-breaking bug and 3 architectural gaps
  (missing positional encoding, missing padding masks, untrained embeddings),
  restoring end-to-end functionality.
- **Results:** 8-epoch training run reduced validation loss from **1.65 → 1.30
  (~21%)** with **zero generation failures**.

## How It Works

**Training**
1. Tokenize English and Hindi sentences and map them to learned embeddings
   (fixed length 64, embedding dim 512).
2. Sample a timestep `t ~ U(0, 1)` and corrupt the clean Hindi embeddings:
   `x_t = sqrt(1 - t) · x_0 + sqrt(t) · ε`.
3. The denoiser takes `x_t`, the timestep embedding and the English embeddings:
   - **cross-attention** — noisy Hindi positions attend to the English sentence
   - **Transformer encoder** (3 layers, 4 heads) — refines the sequence
4. Predict the noise `ε` and minimize the MSE against the true noise.

**Inference**
1. Start from pure Gaussian noise of shape `(max_len, embed_dim)`.
2. Run 50 denoising steps conditioned on the English sentence.
3. "Round" each output vector to a Hindi word by cosine similarity against the
   embedding table (temperature + top-k sampling), then strip padding.

## Fixes Made

| Issue | Effect | Fix |
|---|---|---|
| Inference bug in the decoding step | Generation crashed, so no translation could be produced | Corrected the embedding-matrix reference used for rounding |
| Missing positional encoding | Transformer could not tell word order apart | Added positional embeddings to the input sequence |
| Missing padding masks | Attention and loss were dominated by `PAD` positions | Added key-padding masks and masked the loss |
| Untrained embeddings | Embedding tables stayed random during training | Added embedding parameters to the optimizer |

## Results

| Metric | Value |
|---|---|
| Training run | 8 epochs |
| Validation loss | 1.65 → 1.30 (~21% reduction) |
| Generation failures | 0 |

## Limitations & Next Steps

- The loss is a denoising objective, not a translation-quality metric. Next step:
  evaluate with **BLEU** and **chrF++**.
- Word-level tokenization leads to a large vocabulary and many unknown tokens. Move to
  subword tokenization (BPE / SentencePiece) with Hindi text normalization.
- Predict the clean embedding (`x_0`) with a rounding loss, as in Diffusion-LM,
  to keep word embeddings distinguishable.
- Fixed output length. Add length prediction or an end-of-sentence token.

## Tech Stack

Python, PyTorch, NumPy

## Repo Structure

```
LLM-based-language-translator/
├── diffusion_LLMs.ipynb   # data loading, vocab, diffusion denoiser, training, generation
└── README.md
```

The notebook expects the parallel corpus as `train_data1.json` (English-Hindi
train/validation splits) in the same folder; it isn't included in this repo.

## References

- Li et al., *Diffusion-LM Improves Controllable Text Generation*, NeurIPS 2022
- Gong et al., *DiffuSeq: Sequence to Sequence Text Generation with Diffusion Models*, ICLR 2023
- Vaswani et al., *Attention Is All You Need*, NeurIPS 2017
