#!/bin/sh
# Rebuild web/dreamer.wasm. The compiler comes from the ziglang wheel, used once and not installed in the project.
cd "$(dirname "$0")" && uv run --no-project --python 3.12 --with ziglang==0.13.0 python -m ziglang cc --target=wasm32-freestanding \
  -O3 -ffast-math -msimd128 -mbulk-memory -fvisibility=hidden -nostdlib -Wl,--no-entry -Wl,--export-dynamic -Wl,--strip-all -o ../dreamer.wasm dreamer.c
