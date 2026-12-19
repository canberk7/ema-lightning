# Security

## Reporting

Report vulnerabilities privately through
[GitHub private vulnerability reporting](https://github.com/canberk7/ema-lightning/security/advisories/new).
Do not open a public issue for them.

## Threat model

- **Weights.** `EMA()` downloads `ema.pt` and `decoder.pt` from
  `canberkkkkkk/ema-lightning` on Hugging Face and loads them with
  `torch.load(..., weights_only=True)`, so a checkpoint can hold only tensors and
  plain values and cannot run code when it loads. Only load weights from sources
  you trust; this protection must not be removed.
- **Text.** Input text is untrusted. The frontend never raises on it: invalid
  characters are cleaned and a failing normalizer keeps the text as written.
- **Local files.** `say(path=...)` writes WAV files only where you point it, and
  the batch-size cache goes under `$XDG_CACHE_HOME/ema_lightning`.
- No network access happens apart from the weight download.

Keep weights, audio, environments and credentials out of Git.
