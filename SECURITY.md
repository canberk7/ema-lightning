# Security

## Reporting

Report vulnerabilities privately through
[GitHub private vulnerability reporting](https://github.com/canberk7/ema-lightning/security/advisories/new).
If that page is unavailable, open an issue that asks for a private contact and
contains no details of the vulnerability.

## Threat model

- **Weights.** `EMA()` fetches `config.json`, `ema.pt` and `decoder.pt` from
  `canberkkkkkk/ema-lightning` on Hugging Face and loads the two checkpoints with
  `torch.load(..., weights_only=True)`, so a checkpoint can hold only tensors and
  plain values and cannot run code when it loads. Only load weights from sources
  you trust; this protection must not be removed. It holds only on `torch>=2.6`,
  the package's minimum; earlier releases can be bypassed (CVE-2025-32434).
- **Text.** Input text is untrusted. The frontend never raises on it: invalid
  characters are cleaned and a failing normalizer keeps the text as written.
- **Local files.** `say(path=...)` writes WAV files only where you point it, and
  the batch-size cache goes under `$XDG_CACHE_HOME/ema_lightning` (default
  `~/.cache`), or `%LOCALAPPDATA%\ema_lightning` on Windows.
- No network access happens apart from the Hugging Face fetch above.

Keep weights, audio, environments and credentials out of Git.
