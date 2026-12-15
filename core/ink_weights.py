# Copyright 2026 the HuggingFace Team. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Original checkpoint mapping and expert conversion adapted from Transformers 5.24.0."""

import re

import torch

_PREFIX = "model.llm."
_LAYER = re.compile(r"layers\.(\d+)\.(.*)")
_DIRECT = {
    "embed_tokens.weight": "embed.weight",
    "embed_tokens.embed_norm.weight": "embed_norm.weight",
    "norm.weight": "norm.weight",
    "final_input.query": "attn_res.output_query",
}
_ATTN = {
    "q_proj.linear.weight": "wq_du.weight",
    "k_proj.linear.weight": "wk_dv.weight",
    "v_proj.linear.weight": "wv_dv.weight",
    "o_proj.linear.weight": "wo_ud.weight",
    "q_proj.norm.scale": "q_l2_clip.scale",
    "o_proj.gate_proj.weight": "gate_attn.weight",
    "sink_proj.weight": "attn_sink_proj.weight",
    "relative_position_bias.linear.weight": "wr_du.weight",
    "relative_position_bias.norm.scale": "rel_l2_clip.scale",
    "relative_position_bias.proj": "rel_logits_proj.proj",
}
_LAYER_DIRECT = {
    "input_layernorm.weight": "attn_norm.weight",
    "post_attention_layernorm.weight": "mlp_norm.weight",
    "q_input_layernorm.weight": "q_input_norm.weight",
    "k_input_layernorm.weight": "k_input_norm.weight",
    "v_input_layernorm.weight": "v_input_norm.weight",
    "post_attention_convolution.conv1d.weight": "attn_sconv.weight",
    "post_mlp_convolution.conv1d.weight": "mlp_sconv.weight",
    "mlp.gate.weight": "mlp.gate.weight",
    "mlp.gate.e_score_correction_bias": "mlp.gate.bias",
}


def source_key(name):
    """Name of an untransformed parameter or buffer in the original checkpoint."""
    if name in _DIRECT:
        return _PREFIX + _DIRECT[name]
    layer, suffix = _LAYER.fullmatch(name).groups()
    if suffix == "attention_input.query":
        return f"{_PREFIX}attn_res.attn_queries.{int(layer) - 1}"
    if suffix == "mlp_input.query":
        return f"{_PREFIX}attn_res.mlp_queries.{layer}"
    prefix = f"{_PREFIX}layers.{layer}."
    if suffix in _LAYER_DIRECT:
        return prefix + _LAYER_DIRECT[suffix]
    if suffix.startswith("self_attn."):
        attention = suffix.removeprefix("self_attn.")
        if attention in _ATTN:
            return prefix + "attn." + _ATTN[attention]
        branch, conv = attention.split("_proj.sconv.")
        original = {
            "conv1d.weight": "weight",
            "static_weight": "static_w",
            "weight_proj.weight": "weight_proj",
        }
        return f"{prefix}attn.{branch}_sconv.{original[conv]}"
    branch, projection = suffix.split("_message_gate.")
    branch = "attn" if branch == "q" else branch
    original = {
        "down_proj.weight": "down_weight",
        "message_gate_proj.weight": "gain_weight",
        "forget_gate_proj.weight": "forget_weight",
    }
    return f"{prefix}controllers.{branch}.{original[projection]}"


def _expert_prefix(name):
    layer, suffix = _LAYER.fullmatch(name).groups()
    stem = "w13" if suffix == "mlp.experts.gate_up_proj" else "w2"
    return f"{_PREFIX}layers.{layer}.mlp.experts.{stem}_weight", stem == "w13"


def _expert_weight(bank, name, device):
    key, gate_up = _expert_prefix(name)
    packed = bank[key]
    scales = bank[key + "_scale"]
    nvfp4 = key + "_amax" in bank
    experts, rows, columns = packed.shape
    if nvfp4:
        columns *= 2
        codes = torch.tensor(
            [
                0.0,
                0.5,
                1.0,
                1.5,
                2.0,
                3.0,
                4.0,
                6.0,
                -0.0,
                -0.5,
                -1.0,
                -1.5,
                -2.0,
                -3.0,
                -4.0,
                -6.0,
            ],
            device=device,
            dtype=torch.float32,
        )
        byte = torch.arange(256, device=device)
        lookup = torch.stack((codes[byte & 15], codes[byte >> 4]), -1)
        factor = bank[key + "_amax"].to(device, torch.float32) / bank[
            key + "_outer_scale_denominator"
        ].to(device, torch.float32)
    output = torch.empty((experts, rows, columns), device=device, dtype=torch.bfloat16)
    for start in range(0, experts, 8):
        batch = slice(start, start + 8)
        block_scale = scales[batch].to(device).float()
        values = packed[batch].to(device)
        if nvfp4:
            values = (
                lookup[values.long()].view(*block_scale.shape, 16)
                * block_scale[..., None]
            )
            values = values * factor[batch, None, None, None]
        else:
            values = (
                values.float().view(*block_scale.shape, 32)
                * torch.exp2(block_scale - 127)[..., None]
            )
        values = values.reshape(-1, rows, columns)
        if gate_up:
            output[batch, : rows // 2].copy_(values[:, ::2])
            output[batch, rows // 2 :].copy_(values[:, 1::2])
        else:
            output[batch].copy_(values)
    return output


def _weight(bank, name, device):
    if ".mlp.experts." in name:
        return _expert_weight(bank, name, device)
    if name == "message_input.query":
        query = bank[_PREFIX + "middle_cycle_cross_pass_queries"].unflatten(0, (-1, 2))
        kv = bank[_PREFIX + "middle_cycle_cross_pass_kv_queries"].unflatten(0, (-1, 2))
        return torch.cat((query[:, :1], kv, query[:, 1:]), dim=1).to(
            device, torch.float32
        )
    key = source_key(name)
    fp32 = (
        name.endswith(
            (
                ".query",
                ".conv1d.weight",
                ".forget_gate_proj.weight",
                ".message_gate_proj.weight",
            )
        )
        or ".mlp.gate." in name
    )
    return bank[key].to(device, torch.float32 if fp32 else torch.bfloat16)


def load_weights(model, bank, device):
    named = list(model.named_parameters()) + list(model.named_buffers())
    for name, template in named:
        value = _weight(bank, name, device)
        if value.shape != template.shape:
            raise ValueError(
                f"{name}: checkpoint {value.shape}, expected {template.shape}"
            )
        parent, leaf = name.rsplit(".", 1)
        module = model.get_submodule(parent)
        if leaf in module._parameters:
            value = torch.nn.Parameter(value, requires_grad=False)
        setattr(module, leaf, value)
    head = bank[_PREFIX + "unembed.weight"][: model.config.unpadded_vocab_size]
    return head.to(device, torch.bfloat16).contiguous()
