"""Quantization toward the rad-hard fixed-point target (TRN §16.14).

INT8 dynamic quantization (torch.ao, qnnpack — CPU-runnable) for the MVP; a QAT/brevitas path
is noted for true fixed-point on the flight SoC. Quantization error propagates into pose error,
so the retained accuracy of the geometric heads must be validated after quantizing.
"""

from __future__ import annotations

import torch
import torch.nn as nn


def quantize_dynamic_int8(model: nn.Module) -> nn.Module:
    """Dynamically quantize Linear layers to INT8 (the CPU-runnable MVP path).

    Selects the qnnpack backend (ARM/Apple) when available; on the rad-hard target the
    QAT/fixed-point path replaces this.
    """
    model.eval()
    engines = getattr(torch.backends.quantized, "supported_engines", [])
    if "qnnpack" in engines:
        torch.backends.quantized.engine = "qnnpack"
    elif "fbgemm" in engines:
        torch.backends.quantized.engine = "fbgemm"
    return torch.ao.quantization.quantize_dynamic(model, {nn.Linear}, dtype=torch.qint8)


def model_num_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
