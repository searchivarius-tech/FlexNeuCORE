# FlexNeuCORE (flex-new-core)

[![Pypi version](https://img.shields.io/pypi/v/flexneucore.svg)](http://pypi.python.org/pypi/flexneucore)
[![Downloads](https://pepy.tech/badge/flexneucore)](https://pepy.tech/project/flexneucore)
[![Downloads](https://pepy.tech/badge/flexneucore/month)](https://pepy.tech/project/flexneucore)

FlexNeuCORE is the core neural modeling component of
[FlexNeuART](https://github.com/searchivarius-tech/FlexNeuART), the Flexible
classic and NeurAl Retrieval Toolkit. It contains the neural rankers from
FlexNeuART and tooling to export supported rankers to Hugging Face and
Sentence Transformers.

If you use FlexNeuCORE, please cite our 2020 EMNLP OSS workshop paper.

[Flexible retrieval with NMSLIB and FlexNeuART, 2020. Leonid Boytsov, Eric Nyberg](https://arxiv.org/abs/2010.14848).

## Install from PyPI

```sh
python -m pip install flexneucore
```

For score verification with Sentence Transformers, install `flexneucore[verify]`.

## Install a local build

From this checkout, run `python -m build --wheel`, then install the wheel into a
virtual environment. Use the `verify` extra in that environment for score
comparison through Sentence Transformers. On Intel macOS, Python 3.12 and
PyTorch 2.2.2 were used for local verification. The automated test environment
uses Python 3.12, Transformers 4.51.3, and Sentence Transformers 5.0.0.

## Convert and verify a checkpoint

```sh
flexneucore-convert path/to/model.best path/to/new-export
flexneucore-verify path/to/model.best --hf-model path/to/new-export
flexneucore-verify path/to/model.best --convert-to path/to/another-new-export
```

Use a trusted full FlexNeuART checkpoint created by `ModelSerializer.save_all`.
Native loading uses Python pickle. The original backbone and tokenizer assets
must be available to the converter. The resulting export is independent of
those assets and requires an installed, compatible `flexneucore` wheel.
The export records the Core version to install for reproduction.

Supported exports are `vanilla_bert_stand`, `vanilla_bert` (the CEDR BERT
ranker), `bert_maxp`, `parade_avg`, `parade_max`, `parade_attn`, `parade_transf_pretr`,
and `parade_transf_rand`. The other native rankers can be used directly
through the Core model registry.

```python
from transformers import AutoModelForSequenceClassification, AutoTokenizer

model_id = "path/to/new-export"  # A Hub repository ID works here too.
tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
ranker = AutoModelForSequenceClassification.from_pretrained(model_id, trust_remote_code=True)
features = tokenizer([("query", "document")], padding=True, truncation=True, return_tensors="pt")
scores = ranker(**features).logits[:, 0]
```

For Sentence Transformers, load the same path or ID with
`CrossEncoder(model_id, trust_remote_code=True)` and call `predict` on text
pairs. Exports specify identity activation for raw scores. Authenticate with
Hugging Face before loading a private repo. To verify a real converted model,
pass `--pairs pairs.jsonl` with one `{"query": "...", "document": "..."}` per
line. The verifier also accepts a Hub revision via `--revision`.

Exports preserve the checkpoint's query and document length limits. For
fixed-width tokenizers, you can deliberately change the document token limit:

```python
tokenizer.max_doc_len = 8109
```

The same override is available as `cross_encoder.tokenizer.max_doc_len` for a
Sentence Transformers CrossEncoder. Compare native and HF scores with the same
effective document limit using `flexneucore-verify ... --max-doc-len 8109`.
Longer inputs may use chunk positions outside the training range or exceed
the architecture's positional embedding capacity. A different padding length
can also change scores for shorter documents, so keep the saved limit when
reproducing an experiment.

## Fixtures and tests

`scripts/generate_fixtures.py NEW_DIRECTORY` reproduces the tiny native
checkpoint and HF export cases. Tests fetch the published fixtures and frozen
exports by public HTTPS from the R2 prefix
`flexneuart-data/test-data/neural-ranker-huggingface-export-fixtures/v1/`.
They check the pinned manifest and every file's SHA-256. No R2 credentials
are needed to download them. The test downloader uses curl.

Run `python -m unittest discover -s /path/to/FlexNeuCORE/tests -v`
from outside the checkout to verify the installed wheel. To reuse a downloaded
bundle offline, set `FLEXNEUCORE_FIXTURES` to its directory. The default
download cache is `~/.cache/flexneucore/fixtures-v1`, which can be overridden
with `FLEXNEUCORE_FIXTURE_CACHE`.

For a one-time comparison with the original source, run
`scripts/compare_flexneuart.py FLEXNEUART_CHECKOUT FIXTURE_DIR REPORT_JSON`
with the optional model dependencies installed.
