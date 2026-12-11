"""Monkey-patch Qwen3.5 causal_conv1d_fn with FLA's Triton kernel.

The upstream fallback uses F.conv1d depthwise, which is very slow for the
hybrid SSM layers on this box. FLA ships a Triton implementation that matches
the reference within bf16 noise. Training only; inference uses llama.cpp.
"""
import torch


def enable(verbose: bool = True) -> bool:
    import transformers.models.qwen3_5.modeling_qwen3_5 as m

    if getattr(m, "_fla_conv_enabled", False):
        return True
    from fla.modules.causal_conv1d import causal_conv1d as fla_conv

    orig = m.causal_conv1d_fn

    def conv(hidden_states, weight, bias=None, activation=None, dilation=1, **kw):
        if (not hidden_states.is_cuda or dilation != 1
                or hidden_states.dtype not in (torch.float16, torch.bfloat16)):
            return orig(hidden_states, weight, bias, activation, dilation, **kw)
        w = weight.squeeze(1) if weight.dim() == 3 else weight
        y, _ = fla_conv(hidden_states.transpose(1, 2).contiguous(), w, bias,
                        activation=activation, backend="triton")
        return y.transpose(1, 2)

    m.causal_conv1d_fn = conv
    m._fla_conv_enabled = True
    if verbose:
        print("[fla-conv] patched causal_conv1d_fn -> FLA Triton", flush=True)
    return True
