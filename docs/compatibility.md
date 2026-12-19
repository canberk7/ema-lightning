# Compatibility

## normalizer-tr

The package requires `normalizer-tr>=0.6,<1`; only the release named here was
checked. The text examples in
[text.md](text.md) were checked against normalizer-tr 0.10.0, the release current
when this page was written. Ordinals such as `3. kat` already read differently
there than in earlier releases, which shows how readings move between minors.

Readings come from normalizer-tr, so they can change between its minor releases:
a brand name, an abbreviation or a symbol may be read differently after an
upgrade, and so can the audio made from it. A new ema-lightning release does not
change them by itself. Pin `normalizer-tr` in your own environment if you need
identical readings over time, and compare before and after when you upgrade.

If a reading looks wrong, check it with normalizer-tr directly first:

```python
from normalizer_tr import Normalizer
print(Normalizer().normalize("3. kat", ambiguity_policy="fallback").normalized_text)
```

Reading changes that come with a normalizer-tr bump are listed in the
[changelog](../CHANGELOG.md) under Behavior.

## Python and PyTorch

CPython 3.11, 3.12, 3.13 and 3.14 are tested in CI on a CPU. `torch>=2.1` is
required; `lightning()` needs an NVIDIA GPU and falls back to the plain path
without one.
