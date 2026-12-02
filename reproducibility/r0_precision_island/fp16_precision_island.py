"""VolMax GENA — FP16 remediation R0 v2: minimal precision-island patch candidate (NOT a released fix; re-gate pending).
Author: Claude. v1 (rejected by the R0 Code Gate for verification defects, not for the island itself) is preserved unchanged in
../fp16_remediation_r0/.

Under torch.autocast(float16) the output of `model.layers[8].mlp.Wo` (a bias-free nn.Linear) exceeds the float16 range for
some inputs (M1, confirmed). This module runs ONE chosen submodule in float32 with autocast disabled while every other
operation keeps the stock autocast policy:

    PRIMARY  target "layers.8.mlp.Wo" : y = Wo(x.float())  in float32; y stays float32 and enters the float32 residual sum.
    FALLBACK target "layers.8.mlp"    : the whole layer-8 MLP (Wi, act, gate, GLU product, Wo) in float32.

What it does NOT do (by design): no clipping, clamping, scaling or zeroing of any channel (80, 16 or other); no change to weights,
weight dtype, parameter count, state_dict keys, architecture, config or tokenizer. The original bound `forward` is kept and
restored by `remove()`. Scope: autocast inference with float32 weights. Half-precision weights (model.half()) are refused.

v2 changes (Gate R0-M1): (a) the device is detected from positional AND keyword tensor arguments; a call without any tensor
argument is refused instead of silently assuming "cuda"; (b) nested islands are refused: an island cannot be installed on a
module whose ancestor or descendant already carries one (e.g. FALLBACK on layers.8.mlp plus PRIMARY on layers.8.mlp.Wo).
"""
import contextlib
import itertools
import torch

PRIMARY = "layers.8.mlp.Wo"
FALLBACK = "layers.8.mlp"
_MARK = "_volmax_fp32_island"


def _base(model):
    return model.model if hasattr(model, "model") and hasattr(model.model, "layers") else model


def _resolve(model, target):
    mod = _base(model)
    for part in target.split("."):
        mod = mod[int(part)] if part.isdigit() else getattr(mod, part)
    return mod


def _up(x):
    return x.float() if torch.is_tensor(x) and x.is_floating_point() else x


def installed_islands(model):
    """names (relative to the encoder) of every module that currently carries an island"""
    return [n for n, m in _base(model).named_modules() if getattr(vars(m).get("forward"), _MARK, None)]


class PrecisionIsland:
    """Handle returned by apply_fp32_island(); call remove() to restore the stock forward exactly."""

    def __init__(self, module, target):
        self.module, self.target = module, target
        self._orig = module.forward          # bound method of the stock class
        self.calls = 0

        def forward(*args, **kwargs):
            self.calls += 1
            dev = next((a.device.type for a in itertools.chain(args, kwargs.values()) if torch.is_tensor(a)), None)
            if dev is None:
                raise RuntimeError("precision island: no tensor argument, cannot determine the autocast device")
            ctx = torch.autocast(device_type=dev, enabled=False) if torch.is_autocast_enabled(dev) else contextlib.nullcontext()
            with ctx:
                return self._orig(*[_up(a) for a in args], **{k: _up(v) for k, v in kwargs.items()})
        setattr(forward, _MARK, target)
        module.forward = forward             # instance attribute; class, weights and state_dict untouched

    def remove(self):
        if getattr(vars(self.module).get("forward"), _MARK, None) != self.target:
            raise RuntimeError("island already removed or replaced")
        del self.module.forward              # falls back to the class method -> stock behaviour


def apply_fp32_island(model, target=PRIMARY):
    if target not in (PRIMARY, FALLBACK):
        raise ValueError(f"R0 allows only {PRIMARY!r} or {FALLBACK!r}")
    mod = _resolve(model, target)
    for other in installed_islands(model):
        if other == target:
            raise RuntimeError("island already installed on this module")
        if other.startswith(target + ".") or target.startswith(other + "."):
            raise RuntimeError(f"nested precision islands are not supported ({other!r} already installed, requested {target!r})")
    if any(p.dtype != torch.float32 for p in mod.parameters()):
        raise RuntimeError("R0 scope: target weights must be float32 (autocast inference); half-precision weights are refused")
    return PrecisionIsland(mod, target)
