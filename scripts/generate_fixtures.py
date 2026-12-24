"""Generate tiny portable native checkpoints, frozen exports, and reference scores."""
import argparse
import hashlib
import json
from pathlib import Path

import torch
from transformers import BertConfig, BertModel, BertTokenizerFast

from flexneucore.export import convert, load_native
from flexneucore.models.base import ModelSerializer
from flexneucore.verify import default_pairs, native_scores, verify

CASES = {
    "vanilla_bert_stand": ("vanilla_bert_stand", {"max_doc_len": 24}),
    "vanilla_bert_stand_mean": ("vanilla_bert_stand", {"use_mean_pool": True, "max_doc_len": 24}),
    "vanilla_bert": ("vanilla_bert", {}),
    "bert_maxp": ("bert_maxp", {"window_size": 10, "stride": 7}),
    "parade_avg": ("parade_avg", {"window_size": 10, "stride": 7}),
    "parade_max": ("parade_max", {"window_size": 10, "stride": 7}),
    "parade_attn": ("parade_attn", {"window_size": 10, "stride": 7}),
    "parade_transf_pretr": ("parade_transf_pretr", {
        "window_size": 10, "stride": 7, "use_sep": True, "bert_aggreg_flavor": "aggregator",
    }),
    "parade_transf_rand": ("parade_transf_rand", {
        "window_size": 10, "stride": 7, "use_pos_emb": False, "aggreg_head_qty": 4,
    }),
    "parade_transf_rand_positional": ("parade_transf_rand", {
        "window_size": 10, "stride": 7, "use_pos_emb": True, "aggreg_head_qty": 4,
    }),
}


def create_backbone(path, width):
    path.mkdir()
    vocab = "[PAD]\n[UNK]\n[CLS]\n[SEP]\n[MASK]\nshort\nquery\ndocument\none\nmore\n"
    (path / "vocab.txt").write_text(vocab)
    tokenizer = BertTokenizerFast(vocab_file=str(path / "vocab.txt"), model_max_length=32)
    tokenizer.save_pretrained(path)
    BertModel(BertConfig(
        vocab_size=len(tokenizer), max_position_embeddings=32, hidden_size=width,
        num_attention_heads=2, num_hidden_layers=1, intermediate_size=width * 2,
    )).save_pretrained(path)


def generate(root):
    root.mkdir(parents=True)
    torch.set_num_threads(1)
    torch.manual_seed(20261209)
    create_backbone(root / "backbone", 12)
    create_backbone(root / "aggregator", 8)
    references = {}
    for case, (name, options) in CASES.items():
        options = dict(options)
        holder = ModelSerializer(name)
        holder.max_query_len = 5
        holder.max_doc_len = options.pop("max_doc_len", 42)
        holder.model_args_processed = {"bert_flavor": "backbone", **options}
        args = {
            key: str(root / value) if key in {"bert_flavor", "bert_aggreg_flavor"} else value
            for key, value in holder.model_args_processed.items()
        }
        holder.model = holder.model_class(**args).eval()
        checkpoint = root / f"{case}.native"
        holder.save_all(str(checkpoint))
        exported = convert(checkpoint, root / "hf" / case)
        pairs = default_pairs(holder)
        verify(checkpoint, str(exported), pairs)
        references[case] = {
            "pairs": [{"query": q, "document": d} for q, d in pairs],
            "scores": native_scores(load_native(checkpoint), pairs).tolist(),
        }

    (root / "reference.json").write_text(json.dumps(references, indent=2) + "\n")
    (root / "README.txt").write_text(
        "Tiny deterministic random-weight fixtures for FlexNeuCORE export tests.\n"
        "Generate with scripts/generate_fixtures.py NEW_DIRECTORY, with the Core wheel and verify extra installed.\n"
        f"Generated with torch {torch.__version__}.\n"
    )
    checksums = {
        path.relative_to(root).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(root.rglob("*")) if path.is_file()
    }
    (root / "manifest.json").write_text(json.dumps(checksums, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    generate(parser.parse_args().output.resolve())
