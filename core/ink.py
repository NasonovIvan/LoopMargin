# Copyright 2026 the HuggingFace Team. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Native PyTorch text prefill for Inkling-2-Mini, adapted from Transformers 5.24.0."""

from types import SimpleNamespace

import torch
from noise import perturb
from torch.utils.checkpoint import checkpoint

from ink_layers import (
    Inkling2LoopBlockAttentionResidual,
    Inkling2LoopFullDecoderLayer,
    Inkling2LoopFullLoopDecoderLayer,
    Inkling2LoopMessageAttentionResidual,
    Inkling2LoopNormedEmbedding,
    Inkling2LoopRMSNorm,
    Inkling2LoopSlidingDecoderLayer,
    Inkling2LoopSlidingLoopDecoderLayer,
)
from ink_weights import load_weights


def _text_config(config):
    values = dict(config["text_config"])
    loop = values.pop("loop_config")
    values.update(
        conv_kernel_size=values["sconv_kernel_size"],
        moe_intermediate_size=values["intermediate_size"],
        routed_scaling_factor=values["route_scale"],
        num_local_experts=values["n_routed_experts"],
        attention_dropout=0.0,
        scoring_func=values.get("scoring_func", "sigmoid"),
        pad_token_id=values.get("pad_token_id"),
        loop_layer_index_start=loop["core_start"],
        loop_layer_index_end=loop["core_end"],
        loop_gate_rank=loop["gate_rank"],
        _attn_implementation="eager",
    )
    local = set(values["local_layer_ids"])
    values["layer_types"] = [
        "hybrid_sliding" if index in local else "hybrid"
        for index in range(values["num_hidden_layers"])
    ]
    if loop["num_passes"] != 3 or loop.get("is_varloop", False):
        raise ValueError(
            "This runner expects the fixed three-pass Inkling-2-Mini checkpoint"
        )
    return SimpleNamespace(**values)


class _TextModel(torch.nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.embed_tokens = Inkling2LoopNormedEmbedding(
            config.vocab_size,
            config.hidden_size,
            config.pad_token_id,
            config.rms_norm_eps,
        )
        self.final_input = Inkling2LoopBlockAttentionResidual(config)
        self.norm = Inkling2LoopRMSNorm(config.hidden_size, config.rms_norm_eps)
        self.message_input = Inkling2LoopMessageAttentionResidual(config)
        classes = {
            ("hybrid_sliding", False): Inkling2LoopSlidingDecoderLayer,
            ("hybrid_sliding", True): Inkling2LoopSlidingLoopDecoderLayer,
            ("hybrid", False): Inkling2LoopFullDecoderLayer,
            ("hybrid", True): Inkling2LoopFullLoopDecoderLayer,
        }
        self.layers = torch.nn.ModuleList(
            [
                classes[
                    kind,
                    config.loop_layer_index_start
                    <= index
                    < config.loop_layer_index_end,
                ](config, index)
                for index, kind in enumerate(config.layer_types)
            ]
        )

    def forward(self, ids, row, pos, *, depths=(2, 3)):
        embedding = perturb(self.embed_tokens(ids))
        initial = (
            embedding,
            embedding.new_empty((*embedding.shape[:2], 0, embedding.shape[-1])),
        )
        position = torch.arange(ids.shape[1], device=ids.device)
        distance = position[:, None] - position[None, :]
        future = distance < 0
        floor = torch.finfo(embedding.dtype).min
        masks = {
            "full_attention": embedding.new_zeros(distance.shape).masked_fill(
                future, floor
            ),
            "sliding_attention": embedding.new_zeros(distance.shape).masked_fill(
                future | (distance >= self.config.sliding_window_size), floor
            ),
        }
        core_start = self.config.loop_layer_index_start
        core_end = self.config.loop_layer_index_end

        def run(first, end, state, previous=None):
            hidden, blocks = state
            for index in range(first, end):
                layer = self.layers[index]
                keywords = {}
                if previous is not None:
                    keywords["messages"] = self.message_input(*previous, index - first)
                # Recompute downstream activations during LoRA training only.
                fn = layer
                if torch.is_grad_enabled() and (
                    hidden.requires_grad
                    or blocks.requires_grad
                    or "messages" in keywords
                ):
                    from functools import partial

                    fn = partial(
                        checkpoint, layer, use_reentrant=False, preserve_rng_state=False
                    )
                result = fn(
                    hidden,
                    blocks,
                    attention_mask=masks[layer.attention_type],
                    relative_distance=distance,
                    position_ids=position[None, :],
                    **keywords,
                )
                if layer.is_block_boundary:
                    blocks = torch.cat((blocks, hidden.unsqueeze(-2)), dim=-2)
                hidden = result
            return hidden, blocks

        prelude = run(0, core_start, initial)
        block_offset = prelude[1].shape[-2] + 1
        core = run(core_start, core_end, prelude)
        output = []
        for depth in range(1, max(depths) + 1):
            if depth > 1:
                previous = core[1][..., block_offset:, :], core[0]
                core = run(core_start, core_end, prelude, previous)
            if depth in depths:
                hidden, blocks = run(core_end, len(self.layers), core)
                # The final residual attention mixes blocks of each position independently.
                mixed = self.final_input(
                    blocks[row, pos].unsqueeze(0), hidden[row, pos].unsqueeze(0)
                )[0]
                output.append(self.norm(mixed).to(embedding.dtype).squeeze(0))
        return torch.stack(output, dim=1)


@torch.inference_mode()
def evaluate(bank, config, groups):
    """Return unpadded BF16 head and normalized BF16 states at passes 2 and 3."""
    groups = list(groups)
    if not groups:
        raise ValueError(
            "At least one input group is required to select the output device"
        )
    device = groups[0][0].device
    for ids, row, pos in groups:
        if ids.ndim != 2 or not (row.ndim == pos.ndim == 1 and row.shape == pos.shape):
            raise ValueError("Expected group (ids[B,L], row[N], pos[N])")
        if any(t.device != device or t.dtype != torch.long for t in (ids, row, pos)):
            raise ValueError("Group tensors must be torch.long on the same device")
    text_config = _text_config(config)
    with torch.device("meta"):
        model = _TextModel(text_config).eval()
    with torch.autocast(device_type=device.type, enabled=False):
        head = load_weights(model, bank, device)
        outputs = [model(ids, row, pos) for ids, row, pos in groups]
    return head, outputs
