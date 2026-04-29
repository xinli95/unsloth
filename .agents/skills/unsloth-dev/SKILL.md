---
name: unsloth-dev
description: Guidance for developing, testing, and debugging the unsloth ML training library. Use when working on unsloth source code, writing new features, running tests, debugging training issues, or understanding the codebase structure.
---

# Unsloth Development Guide

## Project Overview

Unsloth is a Python library that accelerates LLM fine-tuning (up to 2x faster, 70% less VRAM) through custom Triton kernels and mathematical optimizations. It supports training, RL (GRPO), inference, and model export.

## Directory Structure

```
unsloth/              # Core Python library
  models/             # Model-specific patches (LLaMA, Mistral, Qwen, etc.)
  kernels/            # Custom Triton CUDA kernels
  dataprep/           # Dataset preparation utilities
  optimizers/         # Custom optimizers (e.g., adamw 8-bit)
  registry/           # Model registry and discovery
  trainer.py          # SFTTrainer / RL trainer wrappers
  save.py             # Model export (GGUF, safetensors, etc.)
  chat_templates.py   # Chat template utilities
unsloth_cli/          # CLI entry point (typer-based)
studio/               # Unsloth Studio web UI
tests/
  python/             # Python unit tests (pytest)
  sh/                 # Shell tests for install logic
  run_all.sh          # Run all tests
```

## Running Tests

```bash
# All tests
sh tests/run_all.sh

# Python tests only
python -m pytest tests/python/ -v

# Specific test file
python -m pytest tests/python/test_install_python_stack.py -v

# Filter by test name
python -m pytest tests/python/ -v -k "test_name_pattern"

# Shell tests only
sh tests/sh/test_get_torch_index_url.sh
sh tests/sh/test_torch_constraint.sh
sh tests/sh/test_mac_intel_compat.sh

# Top-level tests (model loader, CLI, etc.)
python -m pytest tests/test_model_registry.py -v
python -m pytest tests/test_loader_glob_skip.py -v
python -m pytest tests/test_cli_export_unpacking.py -v
```

## Key Conventions

- Python 3.9–3.14 compatibility required
- Use `torch.cuda.is_available()` guards for GPU-specific code
- Model patches live in `unsloth/models/<model_name>.py` and are applied at import time
- Heavy operations (Triton kernels, flash attention) should degrade gracefully on CPU
- `unsloth/import_fixes.py` patches third-party libraries; be careful with ordering

## Checking the Environment

```bash
python -c "import unsloth; print(unsloth.__version__)"
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
python -m pytest --collect-only tests/python/  # dry-run to check test discovery
```

## Common Issues

- **Import errors**: Check `unsloth/import_fixes.py` and ensure install order is correct
- **CUDA OOM**: Reduce batch size, enable gradient checkpointing, or use 4-bit quantization
- **Triton kernel failures**: Verify CUDA version compatibility and run with `TRITON_PRINT_AUTOTUNING=1`
- **Test failures in CI**: Tests under `tests/python/` are designed to run without a GPU

## Making Changes

1. Edit source in `unsloth/`
2. Run relevant tests: `python -m pytest tests/python/ -v`
3. For model-specific changes, also run: `python -m pytest tests/test_model_registry.py -v`
4. For CLI changes: `python -m pytest tests/test_cli_export_unpacking.py -v`
5. Verify no regressions: `sh tests/run_all.sh`
