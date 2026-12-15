"""LoRA on the last recurrent attention output projection of Inkling-2-Mini."""

import torch
from torch import nn


class _Adapter:
    def __init__(self, linear):
        self.input_width = linear.in_features
        self.output_width = self.width = linear.out_features
        self._linear = linear
        self._params = None
        linear.register_forward_hook(self._forward)

    def set(self, params):
        """Install caller-owned FP32 factors, or disable this hook with None."""
        if params is not None:
            if not isinstance(params, tuple) or len(params) != 2:
                raise ValueError("Expected (A, B) or None")
            a, b = params
            if (
                a.ndim != 2
                or b.ndim != 2
                or a.shape[0] != self.input_width
                or a.shape[1] == 0
                or b.shape != (a.shape[1], self.output_width)
            ):
                raise ValueError(
                    f"Expected A[{self.input_width},rank], B[rank,{self.output_width}]"
                )
            if any(
                t.dtype != torch.float32 or t.device != self._linear.weight.device
                for t in params
            ):
                raise ValueError("LoRA factors must be FP32 on the projection device")
        self._params = params

    def _forward(self, _module, args, output):
        if self._params is None:
            return output
        a, b = self._params
        (x,) = args
        # The FP32 factors retain FP32 gradients. Match the activation dtype in
        # both products so autograd does not hold a full FP32 attention input.
        return output + ((x @ a.to(x.dtype)) @ b.to(x.dtype)).to(output.dtype)


def connect(net):
    """Attach once to the last layer in the exclusive [core_start, core_end) interval."""
    start = net.config.loop_layer_index_start
    end = net.config.loop_layer_index_end
    if not 0 <= start < end <= len(net.layers):
        raise ValueError("Invalid recurrent layer range")
    projection = net.layers[end - 1].self_attn.o_proj.linear
    if not isinstance(projection, nn.Linear):
        raise TypeError("Expected the post-gate attention output to be nn.Linear")
    if not hasattr(projection, "_ink_lora"):
        projection._ink_lora = _Adapter(projection)
    return projection._ink_lora
