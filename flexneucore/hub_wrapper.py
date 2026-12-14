"""Thin Hugging Face Hub entry points. Install flexneucore before loading."""
from flexneucore.hf import FixedWidthTokenizer, RankerConfig, RankerForSequenceClassification


class FlexNeuConfig(RankerConfig):
    pass


class FlexNeuForSequenceClassification(RankerForSequenceClassification):
    config_class = FlexNeuConfig


class FlexNeuTokenizer(FixedWidthTokenizer):
    pass
