"""Export a trusted full FlexNeuART or FlexNeuCORE native checkpoint."""
import argparse
import json
from pathlib import Path
import shutil

import torch
from transformers import AutoConfig

from . import __version__, native_pickle
from .hf import EXPORT_FORMAT_VERSION, STANDARD_RANKER, SUPPORTED_RANKERS
from .hub_wrapper import FlexNeuConfig, FlexNeuForSequenceClassification
from .models.base import MAX_DOC_LEN, MAX_QUERY_LEN, MODEL_ARGS, MODEL_NAME, MODEL_STATE_DICT, ModelSerializer

_REQUIRED = {MODEL_NAME, MODEL_ARGS, MODEL_STATE_DICT, MAX_QUERY_LEN, MAX_DOC_LEN}


def load_native(path, *, export_only=False):
    path = Path(path).resolve()
    data = torch.load(path, map_location="cpu", weights_only=False, pickle_module=native_pickle)
    if not isinstance(data, dict) or not _REQUIRED <= data.keys():
        raise ValueError("Expected a full native checkpoint saved with ModelSerializer.save_all")
    name = data[MODEL_NAME]
    if export_only and name not in SUPPORTED_RANKERS:
        raise ValueError(f"Hugging Face export is unsupported for ranker {name!r}")
    holder = ModelSerializer(name)
    holder.model_args_processed = dict(data[MODEL_ARGS])
    args = dict(holder.model_args_processed)
    for key in ("bert_flavor", "bert_aggreg_flavor"):
        if key in args:
            asset = path.parent / args[key]
            if asset.is_dir():
                args[key] = str(asset)
    holder.model = holder.model_class(**args).eval()
    holder.model.load_state_dict(data[MODEL_STATE_DICT], strict=True)
    holder.max_query_len = data[MAX_QUERY_LEN]
    holder.max_doc_len = data[MAX_DOC_LEN]
    return holder


def _save_export(holder, output):
    ranker = holder.model
    tokenizer = ranker.tokenizer
    standard = holder.model_name == STANDARD_RANKER
    if not standard and not tokenizer.is_fast:
        raise ValueError("Fixed-width HF exports require a fast backbone tokenizer")
    backbone = ranker.bert.config.to_dict()
    aggregator = getattr(ranker, "bert_aggreg", None)
    aggregator_config = aggregator.config.to_dict() if aggregator is not None else None
    # Validate that the exported configs can reconstruct both encoders without original weights.
    for settings in (backbone, aggregator_config):
        if settings is not None:
            settings.pop("_name_or_path", None)
            model_type = settings["model_type"]
            try:
                AutoConfig.for_model(model_type)
            except ValueError as error:
                raise ValueError(f"Unsupported exported backbone type {model_type!r}") from error

    ranker_args = dict(holder.model_args_processed)
    for key, name in (("bert_flavor", "backbone"), ("bert_aggreg_flavor", "aggregator")):
        if key in ranker_args:
            ranker_args[key] = name
    config = FlexNeuConfig(
        auto_map={
            "AutoConfig": "hub_wrapper.FlexNeuConfig",
            "AutoModelForSequenceClassification": "hub_wrapper.FlexNeuForSequenceClassification",
        },
        num_labels=1,
        export_format_version=EXPORT_FORMAT_VERSION,
        flexneucore_version=__version__,
        ranker_name=holder.model_name,
        ranker_args=ranker_args,
        max_query_len=holder.max_query_len,
        max_doc_len=holder.max_doc_len,
        backbone_config=backbone,
        aggregator_config=aggregator_config,
        tokenizer_metadata={key: getattr(tokenizer, key) for key in (
            "cls_token_id", "sep_token_id", "pad_token", "eos_token", "model_input_names",
        )},
        sentence_transformers={"activation_fn": "torch.nn.modules.linear.Identity"},
    )
    FlexNeuForSequenceClassification(config, ranker=ranker).save_pretrained(output)
    tokenizer.save_pretrained(output)
    tokenizer_file = output / "tokenizer_config.json"
    tokenizer_config = json.loads(tokenizer_file.read_text())
    if standard:
        tokenizer_config["model_max_length"] = 3 + holder.max_query_len + holder.max_doc_len
    else:
        tokenizer_config.update(
            tokenizer_class="FlexNeuTokenizer",
            auto_map={"AutoTokenizer": [None, "hub_wrapper.FlexNeuTokenizer"]},
            max_query_len=holder.max_query_len,
            max_doc_len=holder.max_doc_len,
        )
    tokenizer_file.write_text(json.dumps(tokenizer_config, indent=2) + "\n")
    shutil.copyfile(Path(__file__).with_name("hub_wrapper.py"), output / "hub_wrapper.py")


def convert(checkpoint, output):
    output = Path(output)
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Output directory already exists: {output}")
    holder = load_native(checkpoint, export_only=True)
    output.mkdir(parents=True)
    try:
        _save_export(holder, output)
    except BaseException:
        shutil.rmtree(output)
        raise
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", help="Trusted full native checkpoint")
    parser.add_argument("output", help="New Hugging Face export directory")
    args = parser.parse_args()
    print(convert(args.checkpoint, args.output))


if __name__ == "__main__":
    main()
