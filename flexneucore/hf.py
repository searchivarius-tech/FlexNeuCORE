"""Hugging Face integration for the version 1 FlexNeuCORE export format."""
from types import SimpleNamespace

from transformers import AutoConfig, AutoModel, PretrainedConfig, PreTrainedModel, PreTrainedTokenizerFast
from transformers.modeling_outputs import SequenceClassifierOutput
from transformers.tokenization_utils_base import BatchEncoding

from .models import model_registry
from .models.utils import MODEL_INIT
from .pair_encoding import PAIR_FIELDS, encode_pairs

EXPORT_FORMAT_VERSION = 1
STANDARD_RANKER = "vanilla_bert_stand"
SUPPORTED_RANKERS = frozenset((
    STANDARD_RANKER, "vanilla_bert", "bert_maxp", "parade_avg", "parade_max", "parade_attn",
    "parade_transf_pretr", "parade_transf_rand",
))


class RankerConfig(PretrainedConfig):
    model_type = "flexneucore_ranker"


def _make_backbone(settings):
    settings = dict(settings)
    model_type = settings.pop("model_type")
    return AutoModel.from_config(AutoConfig.for_model(model_type, **settings))


def _make_ranker(config):
    tokenizer = SimpleNamespace(**config.tokenizer_metadata)

    def initialize(is_aggreg, is_interact):
        settings = config.aggregator_config if is_aggreg else config.backbone_config
        return _make_backbone(settings), tokenizer

    reset_token = MODEL_INIT.set(initialize)
    try:
        return model_registry.get(config.ranker_name)(**config.ranker_args)
    finally:
        MODEL_INIT.reset(reset_token)


class RankerForSequenceClassification(PreTrainedModel):
    config_class = RankerConfig
    base_model_prefix = "ranker"

    def __init__(self, config, ranker=None):
        super().__init__(config)
        if getattr(config, "export_format_version", None) != EXPORT_FORMAT_VERSION:
            raise ValueError(
                f"Unsupported FlexNeuCORE export format: {getattr(config, 'export_format_version', None)}. "
                f"Check the recorded flexneucore_version ({getattr(config, 'flexneucore_version', 'unknown')})."
            )
        self.ranker = ranker if ranker is not None else _make_ranker(config)

    def forward(self, input_ids=None, attention_mask=None, token_type_ids=None,
                query_tok=None, query_mask=None, doc_tok=None, doc_mask=None, return_dict=True):
        if self.config.ranker_name == STANDARD_RANKER:
            scores = self.ranker(input_ids, token_type_ids, attention_mask)
        else:
            scores = self.ranker(query_tok, query_mask, doc_tok, doc_mask)
        logits = scores.unsqueeze(-1)
        return SequenceClassifierOutput(logits=logits) if return_dict else (logits,)


class FixedWidthTokenizer(PreTrainedTokenizerFast):
    """Use the original fast tokenizer for IDs and Core for query/document padding."""

    model_input_names = list(PAIR_FIELDS)

    def __init__(self, max_query_len, max_doc_len, **kwargs):
        super().__init__(max_query_len=max_query_len, max_doc_len=max_doc_len, **kwargs)
        self.max_query_len = max_query_len
        self.max_doc_len = max_doc_len
        self.backend_tokenizer.no_truncation()
        self.backend_tokenizer.no_padding()

    def tokenize(self, text, pair=None, add_special_tokens=False, **kwargs):
        return self.backend_tokenizer.encode(text, pair, add_special_tokens=add_special_tokens).tokens

    def __call__(self, text=None, text_pair=None, *, return_tensors=None, **kwargs):
        single = isinstance(text, str)
        if text_pair is None:
            if single or not text or not all(isinstance(pair, (list, tuple)) and len(pair) == 2 for pair in text):
                raise ValueError("Supply query/document pairs or separate query and document inputs")
            queries, documents = zip(*text)
        elif single:
            queries, documents = [text], [text_pair]
        else:
            queries, documents = text, text_pair

        def tokenize(value):
            # PreTrainedTokenizerFast.tokenize itself calls self(...).
            return self.backend_tokenizer.encode(value, add_special_tokens=False).ids

        features = encode_pairs(tokenize, queries, documents, self.max_query_len, self.max_doc_len)
        if single and return_tensors is None:
            features = {key: values[0] for key, values in features.items()}
        return BatchEncoding(features, tensor_type=return_tensors)
