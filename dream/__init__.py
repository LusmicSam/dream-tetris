import os

# Read by MLX when it starts, so this comes before any import of it. One training step per GPU submission: with the small
# default ones, every piece of a step waits behind other programs' GPU work.
os.environ.setdefault("MLX_MAX_OPS_PER_BUFFER", "2000")
os.environ.setdefault("MLX_MAX_MB_PER_BUFFER", "2000")
