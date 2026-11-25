"""Mini-SimpleFold: SOTA-aligned C-alpha-only SimpleFold on ProteinFlow.

Residue trunk (DiT) + velocity flow matching + multi-copy SO(3) training +
Euler-Maruyama Langevin SDE sampling + optional pLDDT confidence head,
on ProteinFlow short monomers (max_len 128, configurable via YAML).
"""

from .config import Config, load_config  # noqa: F401
