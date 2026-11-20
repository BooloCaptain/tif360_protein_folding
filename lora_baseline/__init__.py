"""LoRA-ESM2 single-sequence coarse-grained protein structure prediction baseline.

Self-contained baseline: LoRA adaptation on the last N layers of ESM-2 (650M),
a Gaussian geometry head + differentiable NeRF (1D track), and an attention-map
conditioned distogram head (2D track). No imports from the legacy `src/` tree.
"""

__version__ = "0.1.0"
