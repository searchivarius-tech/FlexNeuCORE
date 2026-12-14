"""Resolve FlexNeuART-qualified model objects in trusted native checkpoints."""
from pickle import Unpickler as _Unpickler, load


class Unpickler(_Unpickler):
    def find_class(self, module, name):
        if module == "flexneuart.models" or module.startswith("flexneuart.models."):
            module = "flexneucore" + module[len("flexneuart"):]
        return super().find_class(module, name)
