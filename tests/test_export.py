"""Exercise fresh conversions and the published format-1 exports."""
import json
from pathlib import Path
import socket
import tempfile
import unittest
from unittest.mock import patch

import torch

from fixtures import load_fixtures
from flexneucore.export import convert, load_native
from flexneucore.models.base import ModelSerializer
from flexneucore.verify import native_scores, verify


class ExportTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.fixtures = load_fixtures()
        cls.reference = json.loads((cls.fixtures / "reference.json").read_text())

    def test_fresh_and_frozen_exports(self):
        with tempfile.TemporaryDirectory() as temporary, patch.dict(
            "os.environ", {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"},
        ), patch.object(socket.socket, "connect", side_effect=AssertionError("Scoring must run offline")):
            for case, reference in self.reference.items():
                with self.subTest(case=case):
                    checkpoint = self.fixtures / f"{case}.native"
                    pairs = [(row["query"], row["document"]) for row in reference["pairs"]]
                    torch.testing.assert_close(
                        native_scores(load_native(checkpoint), pairs),
                        torch.tensor(reference["scores"]), atol=1e-5, rtol=1e-4,
                    )
                    output = convert(checkpoint, Path(temporary) / case)
                    verify(checkpoint, str(output), pairs)
                    verify(checkpoint, str(self.fixtures / "hf" / case), pairs)

    def test_reject_invalid_inputs(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            checkpoint = self.fixtures / "vanilla_bert_stand.native"
            with self.assertRaises(FileExistsError):
                convert(checkpoint, root)
            weights = root / "weights"
            torch.save({"weight": torch.zeros(1)}, weights)
            with self.assertRaisesRegex(ValueError, "full native checkpoint"):
                convert(weights, root / "output")
            data = torch.load(checkpoint, map_location="cpu", weights_only=False)
            data["model_name"] = "cedr_drmm"
            torch.save(data, weights)
            with self.assertRaisesRegex(ValueError, "unsupported"):
                convert(weights, root / "output")
            self.assertFalse((root / "output").exists())

    def test_maxp_and_positional_parade_with_document_length_override(self):
        with tempfile.TemporaryDirectory() as temporary, patch.dict(
            "os.environ", {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"},
        ), patch.object(socket.socket, "connect", side_effect=AssertionError("Scoring must run offline")):
            root = Path(temporary)
            for name in ("bert_maxp", "parade_transf_rand"):
                with self.subTest(ranker=name):
                    holder = ModelSerializer(name)
                    holder.model_args_processed = {
                        "bert_flavor": str(self.fixtures / "backbone"),
                        "window_size": 10,
                        "stride": 7,
                    }
                    holder.model = holder.model_class(**holder.model_args_processed).eval()
                    holder.max_query_len = 5
                    holder.max_doc_len = 42
                    checkpoint = root / f"{name}.native"
                    holder.save_all(str(checkpoint))
                    output = convert(checkpoint, root / name)
                    verify(checkpoint, str(output))
                    verify(checkpoint, str(output), max_doc_len=57)
