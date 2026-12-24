"""Compare a native ranker with a fresh or previously exported HF model."""
import argparse
import json
import os
from pathlib import Path

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from .export import convert, load_native


def default_pairs(holder):
    ranker = holder.model
    width = getattr(ranker, "window_size", None)
    if width is None:
        width = ranker.MAXLEN - holder.max_query_len - 3
    width = max(1, min(width, holder.max_doc_len))
    return [
        ("short query", "short document"),
        ("query", " ".join(["document"] * width)),
        ("one more query", " ".join(["document"] * (width + 1))),
        ("query " * (holder.max_query_len + 1), "document " * (holder.max_doc_len + 1)),
    ]


@torch.inference_mode()
def native_scores(holder, pairs):
    queries, documents = zip(*pairs)
    features = holder.model.featurize(holder.max_query_len, holder.max_doc_len, queries, documents)
    return holder.model(*features).reshape(-1).cpu()


@torch.inference_mode()
def verify(checkpoint, hf_model, pairs=None, *, atol=1e-5, rtol=1e-4, revision=None,
           max_doc_len=None):
    from sentence_transformers import CrossEncoder

    holder = load_native(checkpoint, export_only=True)
    if max_doc_len is not None:
        if type(max_doc_len) is not int or max_doc_len <= 0:
            raise ValueError("Maximum document length must be a positive integer")
        holder.max_doc_len = max_doc_len
    pairs = default_pairs(holder) if pairs is None else pairs
    if not pairs:
        raise ValueError("Verification requires at least one query/document pair")
    settings = {
        "trust_remote_code": True,
        "local_files_only": os.environ.get("HF_HUB_OFFLINE") == "1",
        "revision": revision,
    }
    tokenizer = AutoTokenizer.from_pretrained(hf_model, **settings)
    model = AutoModelForSequenceClassification.from_pretrained(hf_model, **settings).eval()
    cross = CrossEncoder(hf_model, device="cpu", **settings)
    if max_doc_len is not None:
        for active_tokenizer in (tokenizer, cross.tokenizer):
            if not hasattr(active_tokenizer, "max_doc_len"):
                raise ValueError("Document-length overrides require a fixed-width tokenizer")
            active_tokenizer.max_doc_len = max_doc_len
    if not isinstance(cross.activation_fn, torch.nn.Identity):
        raise ValueError("Export must configure CrossEncoder to return raw scores with identity activation")
    failures = []
    maximum = 0.0
    for indices in [[i] for i in range(len(pairs))] + [list(range(len(pairs)))]:
        batch = [pairs[i] for i in indices]
        expected = native_scores(holder, batch)
        data = tokenizer(list(batch), padding=True, truncation=True, return_tensors="pt")
        results = {
            "Transformers": model(**data).logits.squeeze(-1).cpu(),
            "CrossEncoder": torch.as_tensor(cross.predict(batch, batch_size=len(batch), show_progress_bar=False)),
        }
        for name, actual in results.items():
            if actual.shape != expected.shape:
                failures.append(f"{name}: expected shape {expected.shape}, got {actual.shape}")
                continue
            errors = (expected - actual).abs().nan_to_num(nan=float("inf"))
            maximum = max(maximum, errors.max().item())
            finite = torch.isfinite(expected) & torch.isfinite(actual)
            valid = finite & torch.isclose(actual, expected, atol=atol, rtol=rtol)
            for offset in (~valid).nonzero().flatten().tolist():
                failures.append(
                    f"{name}, batch size {len(batch)}, pair {indices[offset] + 1}: "
                    f"native={expected[offset].item():.9g}, exported={actual[offset].item():.9g}"
                )
    print(f"{holder.model_name}: maximum absolute score error {maximum:.9g}")
    if failures:
        raise AssertionError("\n".join(failures))
    return maximum


def read_pairs(path):
    pairs = []
    for line in Path(path).read_text().splitlines():
        if line.strip():
            row = json.loads(line)
            pairs.append((row["query"], row["document"]))
    return pairs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint")
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--convert-to")
    modes.add_argument("--hf-model")
    parser.add_argument("--pairs", help="JSONL file with query and document fields")
    parser.add_argument("--atol", type=float, default=1e-5)
    parser.add_argument("--rtol", type=float, default=1e-4)
    parser.add_argument("--revision")
    parser.add_argument("--max-doc-len", type=int,
                        help="Override the document token limit for native and fixed-width HF scoring")
    args = parser.parse_args()
    model = convert(args.checkpoint, args.convert_to) if args.convert_to else args.hf_model
    verify(args.checkpoint, str(model), read_pairs(args.pairs) if args.pairs else None,
           atol=args.atol, rtol=args.rtol, revision=args.revision, max_doc_len=args.max_doc_len)


if __name__ == "__main__":
    main()
