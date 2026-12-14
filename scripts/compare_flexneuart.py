"""One-time migration check against an existing FlexNeuART source checkout."""
import argparse
from contextlib import ExitStack, nullcontext
import json
from pathlib import Path
import subprocess
import string
import sys
import tempfile
from unittest.mock import patch

import torch
from transformers import (
    AutoTokenizer, BartConfig, BartModel, BertConfig, BertModel, BertTokenizerFast,
    LongformerConfig, LongformerModel, T5Config, T5Model,
)

from flexneucore.models import model_registry


def create_extra_backbones(root, tokenizer):
    common = dict(vocab_size=len(tokenizer), pad_token_id=0, bos_token_id=2, eos_token_id=3)
    BartModel(BartConfig(
        **common, d_model=12, encoder_layers=1, decoder_layers=1, max_position_embeddings=64,
        encoder_attention_heads=2, decoder_attention_heads=2, encoder_ffn_dim=24, decoder_ffn_dim=24,
    )).save_pretrained(root / "bart")
    LongformerModel(LongformerConfig(
        **common, hidden_size=12, num_hidden_layers=1, num_attention_heads=2, max_position_embeddings=64,
        attention_window=[4], intermediate_size=24,
    )).save_pretrained(root / "longformer")
    T5Model(T5Config(
        **common, d_model=12, d_ff=24, d_kv=6, num_layers=1, num_decoder_layers=1,
        num_heads=2, n_positions=64, decoder_start_token_id=0,
    )).save_pretrained(root / "t5")
    for name in ("bart", "longformer", "t5"):
        tokenizer.save_pretrained(root / name)


def compare_models(native, core, qlength, dlength, pairs):
    core.load_state_dict(native.state_dict(), strict=True)
    queries, documents = zip(*pairs)
    with torch.inference_mode():
        source_features = native.eval().featurize(qlength, dlength, queries, documents)
        core_features = core.eval().featurize(qlength, dlength, queries, documents)
        torch.testing.assert_close(source_features, core_features, atol=0, rtol=0)
        source_score = native(*source_features)
        core_score = core(*core_features)
        if not (torch.isfinite(source_score).all() and torch.isfinite(core_score).all()):
            raise AssertionError("Non-finite native or Core score")
        torch.testing.assert_close(core_score, source_score, atol=1e-5, rtol=1e-4)
    return float((source_score - core_score).abs().max())


def compare(source, fixtures, scratch):
    sys.path.insert(0, str(source))
    from flexneuart.models import model_registry as native_registry
    from flexneuart.models.colbert.config.config import ColBERTConfig as NativeColBERTConfig
    from flexneuart.models.colbert.hf_colbert import HF_ColBERT as NativeColBERT
    from flexneuart.models.experimental.mosaicbert import mosaicbert as native_mosaic
    from flexneucore.models.colbert.config.config import ColBERTConfig
    from flexneucore.models.colbert.hf_colbert import HF_ColBERT
    from flexneucore.models.experimental.mosaicbert import mosaicbert as core_mosaic

    torch.set_num_threads(1)
    torch.manual_seed(117)
    backbone = str(fixtures / "backbone")
    aggregator = str(fixtures / "aggregator")
    tokenizer = AutoTokenizer.from_pretrained(backbone)
    tokenizer.bos_token = tokenizer.cls_token
    tokenizer.eos_token = tokenizer.sep_token
    create_extra_backbones(scratch, tokenizer)
    colbert_path = scratch / "colbert"
    colbert_path.mkdir()
    colbert_vocab = ["[PAD]"] + [f"[unused{i}]" for i in range(99)]
    colbert_vocab += ["[UNK]", "[CLS]", "[SEP]", "[MASK]", "query", "document", "short"] + list(string.punctuation)
    vocab_file = colbert_path / "vocab.txt"
    vocab_file.write_text("\n".join(colbert_vocab) + "\n")
    BertTokenizerFast(vocab_file=str(vocab_file)).save_pretrained(colbert_path)
    BertModel(BertConfig(
        vocab_size=len(colbert_vocab), hidden_size=12, intermediate_size=24, max_position_embeddings=64,
        num_attention_heads=2, num_hidden_layers=1,
    )).save_pretrained(colbert_path)

    # Only substitute the asset sources required by these models' public constructors.
    mosaic_path = str(scratch / "mosaic")
    mosaic_asset = "mosaicml/mosaic-bert-test"
    native_mosaic.BertModel(native_mosaic.BertConfig(
        vocab_size=len(tokenizer), hidden_size=12, intermediate_size=24, max_position_embeddings=64,
        num_attention_heads=2, num_hidden_layers=1,
    )).save_pretrained(mosaic_path)
    original_tokenizer = AutoTokenizer.from_pretrained

    def get_tokenizer(name, *args, **kwargs):
        if str(name) == "fixture-colbert":
            name = colbert_path
        if str(name) == "bert-base-uncased":
            name = backbone
        return original_tokenizer(name, *args, **kwargs)

    standard = {"bert_flavor": backbone}
    window = dict(standard, window_size=10, stride=7)
    config = dict(dim=6, query_maxlen=8, doc_maxlen=24, mask_punctuation=True)
    ndrm = {
        "model_type": "ndrm3",
        "embeddings": (
            {"UNK": 0, "<S>": 1, "</S>": 2, "query": 3, "document": 4},
            torch.rand(5, 8), 8,
        ),
        "idfs": {"query": 1., "document": 1.},
        "max_terms_doc": 32, "num_hidden_nodes": 8, "num_attn_heads": 2,
        "conv_window_size": 3, "rbf_kernel_pool_size": 4, "rbf_kernel_pool_stride": 2,
    }
    smoke = {
        "bert_maxp": window, "bert_sump": window,
        "cedr_knrm": standard, "cedr_drmm": standard,
        "cedr_pacrr": dict(standard, max_query_len=5),
        "parade_transf_wquery_pretr": dict(window, bert_aggreg_flavor=aggregator),
        "parade_lateir_transf": dict(window, bert_aggreg_flavor=aggregator, bert_interact_flavor=aggregator),
        "longformer": {"bert_flavor": str(scratch / "longformer")},
        "biencoder_sbert": {"model_name": backbone},
        "colbert": {"bert_flavor": "fixture-colbert", "colbert_config": ColBERTConfig(**config)},
        "mores_plus": {"bart_flavor": str(scratch / "bart"), "window_size": 10, "stride": 7},
        "mosaic_bert": {"bert_flavor": mosaic_asset},
        "ndrm": ndrm,
        "t5_enc": {"t5_flavor": str(scratch / "t5")},
        "t5_encdec": {"t5_flavor": str(scratch / "t5")},
    }
    references = json.loads((fixtures / "reference.json").read_text())
    results = {}
    cases = {}
    for case, reference in references.items():
        checkpoint = torch.load(fixtures / f"{case}.native", map_location="cpu", weights_only=False)
        name = checkpoint["model_name"]
        args = {
            key: str(fixtures / value) if key in {"bert_flavor", "bert_aggreg_flavor"} else value
            for key, value in checkpoint["model_args"].items()
        }
        pairs = [(p["query"], p["document"]) for p in reference["pairs"]]
        cases[case] = (name, args, pairs, checkpoint)
    smoke_pairs = [("query", "short document"), ("query", "document " * 24)]
    for name, args in smoke.items():
        cases[name] = (name, args, smoke_pairs, None)
    assert {name for name, _, _, _ in cases.values()} == set(model_registry.names())
    assert set(native_registry.registered) == set(model_registry.names())

    with ExitStack() as stack:
        stack.enter_context(patch.object(AutoTokenizer, "from_pretrained", side_effect=get_tokenizer))
        for colbert in (NativeColBERT, HF_ColBERT):
            load = colbert.from_pretrained
            stack.enter_context(patch.object(colbert, "from_pretrained", side_effect=lambda _, colbert_config, load=load:
                                             load(str(colbert_path), colbert_config)))
        for mosaic in (native_mosaic, core_mosaic):
            for cls in (mosaic.BertConfig, mosaic.BertModel):
                load = cls.from_pretrained
                stack.enter_context(patch.object(cls, "from_pretrained", side_effect=lambda _, *args, load=load, **kwargs:
                                                 load(mosaic_path, *args, **kwargs)))
        for case, (name, args, pairs, checkpoint) in cases.items():
            try:
                core = model_registry.get(name)(**args)
                native_args = dict(args)
                if name == "colbert":
                    native_args["colbert_config"] = NativeColBERTConfig(**config)
                native = native_registry.registered[name](**native_args)
                if checkpoint is not None:
                    native.load_state_dict(checkpoint["model_weights"])
                qlength = checkpoint["max_query_len"] if checkpoint else 5
                dlength = checkpoint["max_doc_len"] if checkpoint else 30
                # Both implementations explicitly move ColBERT's score inputs to CUDA.
                # On CPU-only hosts compare the same math while keeping those inputs on CPU.
                cpu_colbert = name == "colbert" and not torch.cuda.is_available()
                placement = patch.object(torch.Tensor, "cuda", lambda tensor: tensor) if cpu_colbert else nullcontext()
                with placement:
                    maximum = compare_models(native, core, qlength, dlength, pairs)
                results[case] = {"maximum_absolute_error": maximum}
                if cpu_colbert:
                    results[case]["note"] = "CPU scoring with explicit CUDA tensor transfers bypassed in both rankers"
            except Exception as error:
                results[case] = {"error": f"{type(error).__name__}: {error}"}
            print(f"PARITY {case}: {results[case]}", flush=True)
    commit = subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip()
    return {"flexneuart_commit": commit, "results": results}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("flexneuart", type=Path)
    parser.add_argument("fixtures", type=Path)
    parser.add_argument("report", type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as directory:
        report = compare(args.flexneuart.resolve(), args.fixtures.resolve(), Path(directory))
    args.report.write_text(json.dumps(report, indent=2) + "\n")
    sys.exit(any("error" in result for result in report["results"].values()))
