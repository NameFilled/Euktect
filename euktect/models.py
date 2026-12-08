"""Load Figshare v2 inference tensors and historical GitHub release checkpoints."""

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import torch
import yaml

from .adapter import construct
from .contig_policy import CLASSES
from .standalone_hyenadna_d553021b import HyenaDNAModel


class HistoricalMetadata:
    """Ignore known Lightning/OmegaConf metadata while loading historical tensors."""

    def __setstate__(self, state):
        pass


HISTORICAL_GLOBALS = [
    dict, list, int, defaultdict, Any,
    *((HistoricalMetadata, f"omegaconf.{name}") for name in (
        "nodes.AnyNode", "listconfig.ListConfig", "dictconfig.DictConfig",
        "base.Metadata", "base.ContainerMetadata",
    )),
]
ARCHITECTURE_FIELDS = ("d_model", "n_layer", "d_inner", "vocab_size", "pad_vocab_size_multiple",
                       "resid_dropout", "embed_dropout", "residual_in_fp32")


class HistoricalClassifier(torch.nn.Module):
    def __init__(self, architecture, classes):
        super().__init__()
        self.backbone = HyenaDNAModel(**architecture, use_head=False)
        self.decoder = torch.nn.Linear(architecture["d_model"], classes)

    def forward(self, tokens):
        return self.decoder(self.backbone(tokens)[:, -1, :])


def load_config(checkpoint, config_path=None):
    path = config_path or checkpoint.with_suffix(".json")
    if path.suffix.lower() == ".json":
        config = json.loads(path.read_text(encoding="utf-8"))
        if config["runtime"] == "native":
            if (tuple(config["label_order"]) != CLASSES
                    or config["fragment_length_bp"] != config["architecture"]["width"]
                    or config["fragment_length_bp"] not in (500, 1000, 1500)):
                raise ValueError("Unexpected Figshare v2 native model configuration")
        elif config["runtime"] != "legacy":
            raise ValueError(f"Unknown model runtime in {path}")
        return config
    config = yaml.safe_load(path.read_text(encoding="utf-8"))["model"]
    architecture = {key: config[key] for key in ARCHITECTURE_FIELDS if key in config}
    architecture["layer"] = {k: v for k, v in config["layer"].items() if k != "_name_"}
    return {"runtime": "legacy", "architecture": architecture, "classes": config["d_output"],
            "fragment_length_bp": config["max_seq_len"], "historical_checkpoint": True}


def load_model(checkpoint, config, device):
    if config.get("historical_checkpoint"):
        with torch.serialization.safe_globals(HISTORICAL_GLOBALS):
            saved = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)["state_dict"]
    else:
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)["state_dict"]

    if config["runtime"] == "native":
        from . import standalone_hyenadna_d553021b
        model = construct(standalone_hyenadna_d553021b, **config["architecture"])
        weights = saved
    else:
        model = HistoricalClassifier(config["architecture"], config["classes"])
        weights = {}
        for name, tensor in saved.items():
            if name == "model.lm_head.weight" and config.get("historical_checkpoint"):
                if not torch.equal(tensor, saved["model.backbone.embeddings.word_embeddings.weight"]):
                    raise ValueError("Expected tied language model weights")
                continue
            if name.startswith("model.backbone."):
                name = "backbone." + name.removeprefix("model.")
            elif name.startswith("decoder.0.output_transform."):
                name = "decoder." + name.removeprefix("decoder.0.output_transform.")
            else:
                raise ValueError(f"Unexpected inference tensor {name}")
            weights[name] = tensor
    model.load_state_dict(weights, strict=True)
    return model.to(device).eval()


def bundle_model(models_dir, width):
    checkpoint = Path(models_dir) / "superkingdom" / f"euktect_{width}bp_inference.pt"
    config = load_config(checkpoint)
    if config["runtime"] != "native" or config["fragment_length_bp"] != width:
        raise ValueError(f"Expected Figshare v2 native {width} bp weights in {checkpoint}")
    return checkpoint, config
