"""Stand-ins for the few ComfyUI helpers the vendored SHARP network uses (WanGP port).

The network in sharp/model.py was written against ComfyUI: its layers come from
``comfy.ops.manual_cast`` and it calls a handful of ``comfy.model_management``
functions. This module provides the same names with plain PyTorch so that the
network runs unchanged inside WanGP:

* ``ops``: Linear / Conv2d / ConvTranspose2d / GroupNorm / LayerNorm that skip the
  random initialisation (the checkpoint overwrites every weight) and, like ComfyUI's
  manual cast, bring their weights to the dtype and device of the input when these differ.
* ``model_management``: free-memory query, cache release and the abort checkpoint.
* ``attention_pytorch`` / ``optimized_attention_for_device``: multi-head attention on
  [batch, tokens, channels] tensors through ``scaled_dot_product_attention``.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

_abort_check = None


def set_abort_check(callback) -> None:
    """Install a callable that raises when the user stops the running inference (None removes it)."""
    global _abort_check
    _abort_check = callback


def _cast(weight, bias, x):
    if weight is not None and (weight.dtype != x.dtype or weight.device != x.device):
        weight = weight.to(device=x.device, dtype=x.dtype)
    if bias is not None and (bias.dtype != x.dtype or bias.device != x.device):
        bias = bias.to(device=x.device, dtype=x.dtype)
    return weight, bias


class Linear(nn.Linear):
    def reset_parameters(self):
        return None

    def forward(self, x):
        weight, bias = _cast(self.weight, self.bias, x)
        return F.linear(x, weight, bias)


class Conv2d(nn.Conv2d):
    def reset_parameters(self):
        return None

    def forward(self, x):
        weight, bias = _cast(self.weight, self.bias, x)
        return self._conv_forward(x, weight, bias)


class ConvTranspose2d(nn.ConvTranspose2d):
    def reset_parameters(self):
        return None

    def forward(self, x, output_size=None):
        output_padding = self._output_padding(x, output_size, self.stride, self.padding, self.kernel_size, 2, self.dilation)
        weight, bias = _cast(self.weight, self.bias, x)
        return F.conv_transpose2d(x, weight, bias, self.stride, self.padding, output_padding, self.groups, self.dilation)


class GroupNorm(nn.GroupNorm):
    def reset_parameters(self):
        return None

    def forward(self, x):
        weight, bias = _cast(self.weight, self.bias, x)
        return F.group_norm(x, self.num_groups, weight, bias, self.eps)


class LayerNorm(nn.LayerNorm):
    def reset_parameters(self):
        return None

    def forward(self, x):
        weight, bias = _cast(self.weight, self.bias, x)
        return F.layer_norm(x, self.normalized_shape, weight, bias, self.eps)


class ops:
    Linear = Linear
    Conv2d = Conv2d
    ConvTranspose2d = ConvTranspose2d
    GroupNorm = GroupNorm
    LayerNorm = LayerNorm


class model_management:
    @staticmethod
    def dtype_size(dtype) -> int:
        return torch.empty((), dtype=dtype).element_size()

    @staticmethod
    def get_free_memory(device=None) -> int:
        device = torch.device(device) if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if device.type == "cuda" and torch.cuda.is_available():
            free, _total = torch.cuda.mem_get_info(device)
            # Blocks the caching allocator holds but no tensor uses are free for the next allocation too.
            return int(free + torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device))
        try:
            import psutil
            return int(psutil.virtual_memory().available)
        except Exception:
            return 8 << 30

    @staticmethod
    def throw_exception_if_processing_interrupted() -> None:
        if _abort_check is not None:
            _abort_check()

    @staticmethod
    def soft_empty_cache() -> None:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def attention_pytorch(q, k, v, heads, mask=None, **_kwargs):
    """Multi-head attention on [batch, tokens, heads * head_dim] tensors, returned in the same layout."""
    batch, _tokens, channels = q.shape
    head_dim = channels // heads
    q, k, v = (tensor.view(batch, -1, heads, head_dim).transpose(1, 2) for tensor in (q, k, v))
    out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
    return out.transpose(1, 2).reshape(batch, -1, channels)


def optimized_attention_for_device(_device=None, *_args, **_kwargs):
    def attention(q, k, v, heads, mask=None, transformer_options=None, **kwargs):
        return attention_pytorch(q, k, v, heads, mask=mask)
    return attention
