"""Native ranker registry with imports scoped to the requested model family."""
from importlib import import_module

VANILLA_BERT = "vanilla_bert"

_MODULES = {
    "vanilla_bert_stand": "vanilla_bert_standard",
    VANILLA_BERT: "cedr.cedr_vanilla_bert",
    "cedr_drmm": "cedr.cedr_drmm",
    "cedr_knrm": "cedr.cedr_knrm",
    "cedr_pacrr": "cedr.cedr_pacrr",
    "bert_maxp": "bert_aggreg_p",
    "bert_sump": "bert_aggreg_p",
    "parade_attn": "parade.parade_attn",
    "parade_avg": "parade.parade_avg",
    "parade_max": "parade.parade_max",
    "parade_transf_pretr": "parade.parade_transf",
    "parade_transf_rand": "parade.parade_transf",
    "parade_transf_wquery_pretr": "parade.parade_transf",
    "parade_lateir_transf": "parade.parade_lateir_transf",
    "longformer": "longformer",
    "biencoder_sbert": "biencoder.sbert",
    "colbert": "colbert.colbert_wrapper",
    "mores_plus": "experimental.mores.mores_plus",
    "mosaic_bert": "experimental.mosaicbert.mosaicbert",
    "ndrm": "experimental.ndrm.models_wrapper",
    "t5_enc": "experimental.t5ranker.t5",
    "t5_encdec": "experimental.t5ranker.t5",
}


class Registry:
    def __init__(self):
        self.registered = {}

    def register(self, names):
        names = [names] if isinstance(names, str) else names

        def add(model):
            for name in names:
                self.registered[name] = model
            model.name = names[0]
            return model

        return add

    def get(self, name):
        if name not in self.registered and name in _MODULES:
            import_module(f".{_MODULES[name]}", __name__)
        return self.registered.get(name)

    def names(self):
        return sorted(set(_MODULES) | self.registered.keys())


model_registry = Registry()
register = model_registry.register
