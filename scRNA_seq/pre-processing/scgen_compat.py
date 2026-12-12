"""Compatibility shim: scGen (GitHub master d79e1f0, Oct 2023) with scvi-tools 1.5.

scGen's `SCGENVAE.inference` returns the posterior as `qz_m` / `qz_v`; scvi-tools
>= 1.1 reads `qzm` / `qzv` (MODULE_KEYS) in `get_latent_representation`, which
`batch_removal()` calls. This adds the new key names to the same tensors. The
model, loss and batch-removal algorithm are unchanged.

Import this module before using scgen:  `import scgen_compat  # noqa: F401`
"""

import scgen
from scgen._scgenvae import SCGENVAE

_original_inference = SCGENVAE.inference


def _inference(self, x):
    out = _original_inference(self, x)
    out.setdefault("qzm", out["qz_m"])
    out.setdefault("qzv", out["qz_v"])
    return out


SCGENVAE.inference = _inference

__all__ = ["scgen"]
