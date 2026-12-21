## What and why

Issue assigned to you: #

## Checks

- [ ] `python -m ruff check src tests examples benches`
- [ ] `python -m pytest -q`
- [ ] `benches/callers.py` run on a GPU, if `scheduler.py` changed
- [ ] `CHANGELOG.md` entry, with a Breaking or Behavior note if readings or defaults change
- [ ] Tests added for any change in behavior
- [ ] No weights, audio, environments or credentials committed

## Reading changes

For a change that alters how text is read, show before and after samples:

| Text | Before | After |
|---|---|---|
