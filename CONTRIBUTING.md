# Contributing

For a bug report, include your Mac chip, memory, macOS, compiler and CMake versions, commit, LLM precision, seed and the smallest command that reproduces the problem. Prefer the synthetic inputs in [TESTING.md](TESTING.md). Remove personal paths and sensitive data. Do not upload recordings, model files, tokens, private traces or credentials.

Keep changes focused. For inference changes, run the matching component comparison and a streaming smoke test. Report what you ran and any numerical differences. Keep device and UI integration outside the inference core. If changing an upstream revision, review its license and recheck conversion and comparisons together.
