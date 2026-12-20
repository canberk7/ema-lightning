# Compatibility

## normalizer-tr

The package requires `normalizer-tr>=0.8,<1`; only the release named here was
checked. The text examples in
[text.md](text.md) were checked against normalizer-tr 0.11.1, the release current
when this page was written. Ordinals such as `3. kat` show how readings move
between minors: 0.9 and later read it as "üçüncü kat", 0.8 as "üç. kat".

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

Reading changes that come with a normalizer-tr bump are noted in the
[changelog](../CHANGELOG.md) with a **Behavior** label from the next release on.

## Python and PyTorch

CPython 3.11, 3.12, 3.13 and 3.14 are tested in CI on a CPU on Linux, and CPython
3.13 on Windows and macOS. CI also runs the lowest supported dependencies and the
newest normalizer-tr. `torch>=2.6` is required (older releases allow a
`weights_only` bypass, CVE-2025-32434); `lightning()` needs an NVIDIA GPU and
falls back to the plain path without one.
