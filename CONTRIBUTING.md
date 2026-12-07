# Contributing to Lux

Thank you for your interest in contributing to Lux (PHOTON-R)! This document describes how to get started.

## How to Contribute

1. Check the [Issues](https://github.com/Altena-Works/Lux/issues) for open tasks, or open a new issue to discuss a bug or feature first.
2. Fork the repository and create a branch from `main` (for example, `fix/short-description` or `feat/short-description`).
3. Make your change, add or update tests where appropriate, and make sure the test suite passes.
4. Open a pull request against `main` using the pull request template. Describe what changed and why.

## Development Setup

Lux requires Python 3.10 or later.

```bash
git clone https://github.com/Altena-Works/Lux.git
cd Lux
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

GPU extras (PyTorch, Transformers, and related packages) are optional:

```bash
pip install -e ".[gpu]"
```

## Tests and Style

Run the test suite before opening a pull request:

```bash
pytest
```

Please keep the code style consistent with the surrounding code. If you add a new feature, include tests that cover the new behaviour and update the documentation (README or CHANGELOG) when the change is user-facing.

## Reporting Security Issues

Do not open a public issue for a security vulnerability. See [SECURITY.md](SECURITY.md) and use GitHub's Private vulnerability reporting instead.

## License

By contributing to this repository, you agree that your contributions will be licensed under the same license as the project (Apache License 2.0, see [LICENSE](LICENSE)).
