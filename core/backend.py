"""Use the S44 frozen recurrence and attach only its final shared attention projection."""

from pathlib import Path

import torch
from torch.nn import functional as F

import additional
from bounded import Bank
from model import Huginn, Model, SharedBlock, digest, load
from runtime import EXTRA


def network(tag, config, files, device="cuda"):
    if tag in ("former", "rec", "lat"):
        from independent import make

        return make(tag, files, device)
    if tag == "recsmol":
        import external_net

        width, run, output = external_net.network(
            tag, config, files, device, trainable=True
        )

        def prepare(ids):
            return ids

        def forward(ids, rows, pos, levels, params):
            return run(ids, rows, pos, levels, params)

        return (width, width), prepare, forward, output
    if tag == "ink":
        import ink
        from ink_lora import connect

        with torch.device("meta"):
            net = ink._TextModel(ink._text_config(config["config"])).eval()
        head = ink.load_weights(net, Bank(files), torch.device(device))
        net.requires_grad_(False)
        hook = connect(net)

        def prepare(ids):
            return ids

        def forward(ids, rows, pos, levels, params):
            # Ink's nonreentrant checkpoint recomputes with this hook during backward.
            # The caller completes each backward before changing factors.
            hook.set(params)
            return net(ids, rows, pos, depths=tuple(levels))

        def output(values):
            return 30 * torch.tanh(F.linear(values.to(head.dtype), head).float() / 30)

        return (hook.input_width, hook.output_width), prepare, forward, output

    alias = config.get("backend", tag.replace("think", "ouro"))
    if tag in EXTRA or tag in ("tin", "oll", "exa", "gem", "q4"):
        from extra import Extra

        net = Extra(tag, files, device)
    else:
        weights = load(files, device)
        if config.get("backend") == "muon":
            net = additional.MuonLayout(weights, config["config"])
        else:
            kind = (
                Model
                if alias.startswith("ouro")
                else Huginn if alias == "huginn" else SharedBlock
            )
            net = kind(alias, weights)
    head = net.head

    def forward(prepared, rows, pos, levels, params):
        if hasattr(net, "states"):
            states = net.states(prepared, params, levels)
        else:
            states = (
                x
                for d, x in enumerate(net.steps(prepared, params, max(levels)), 1)
                if d in levels
            )
        return torch.stack([x[rows, pos] for x in states], 1)

    def output(values):
        scores = F.linear(values.to(head.dtype), head).float()
        return 30 * torch.tanh(scores / 30) if tag == "gem" else scores

    return (
        (getattr(net, "attn_width", net.width), net.width),
        net.prepare,
        forward,
        output,
    )
