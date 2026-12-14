#!/usr/bin/env python
#
#  Copyright 2014+ Carnegie Mellon University
#
#  Using some bits from CEDR (for padding and masking):
#  https://github.com/Georgetown-IR-Lab/cedr
#  which has MIT, i.e., Apache 2 compatible license.
#
#  Licensed under the Apache License, Version 2.0 (the "License");
#  you may not use this file except in compliance with the License.
#  You may obtain a copy of the License at
#
#  http://www.apache.org/licenses/LICENSE-2.0
#
#  Unless required by applicable law or agreed to in writing, software
#  distributed under the License is distributed on an "AS IS" BASIS,
#  WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#  See the License for the specific language governing permissions and
#  limitations under the License.
#
from typing import List

import torch

from flexneucore.models.base import BaseModel
from flexneucore.models.utils import init_model, BERT_ATTR
from flexneucore.pair_encoding import PAD_CODE, encode_pairs, fixed_width, fixed_mask

USE_BATCH_COEFF = True
DEFAULT_BERT_DROPOUT = 0.1

class BertBaseRanker(BaseModel):
    """
       The base class for all Transformer-based ranking models.

       We generally/broadly consider these models to be BERT-variants, hence, the name of the base class.
    """

    def __init__(self, bert_flavor, use_trust_remote_code: bool=False):
        """Bert ranker constructor.

                :param bert_flavor:   The name of the underlying Transformer/BERT or a path
                                  to a previously stored model. This will will be passed
                                  to AutoModel.from_pretrained().
                                  One can use quite a few Transformer models as long as
                                  they return an object of the type:
                                  BaseModelOutputWithPoolingAndCrossAttentions.
            :param use_trust_remote_code:   Whether to trust remote code. Default to False.
        """
        super().__init__()
        init_model(self, bert_flavor, use_trust_remote_code=use_trust_remote_code)

    def bert_param_names(self):
        """
        :return: a list of the main BERT-parameters. Because we assigned the main BERT model
                 to an attribute with the name BERT_ATTR, all parameter keys must start with this
                 value followed by a dot.
        """
        return set([k for k in self.state_dict().keys() if k.startswith( f'{BERT_ATTR}.')])

    def featurize(self, max_query_len : int, max_doc_len : int,
                        query_texts : List[str],
                        doc_texts : List[str]) -> tuple:
        """
           "Featurizes" input. Convert input queries and texts to a set of features,
            which are compatible to the model's forward function.

            **ATTENTION!!!** This function *MUST* itself create a batch
            b/c training code does not use a standard PyTorch loader!
        """

        features = encode_pairs(self._tokenize_and_encode, query_texts, doc_texts, max_query_len, max_doc_len)
        return tuple(torch.tensor(values, dtype=torch.float32 if key.endswith("mask") else torch.long)
                     for key, values in features.items())

    def forward(self, **inputs):
        raise NotImplementedError

    def _tokenize_and_encode(self, text):
        """Tokenizes the text and converts tokens to respective IDs

        :param text:  input text
        :return:      an array of token IDs
        """
        toks = self.tokenizer.tokenize(text)
        return self.tokenizer.convert_tokens_to_ids(toks)

    @staticmethod
    def _pad_crop(items, max_len, pad_code=PAD_CODE):
        return torch.tensor(fixed_width(items, max_len, pad_code)).long()

    @staticmethod
    def _mask(items, max_len):
        return torch.tensor(fixed_mask(items, max_len)).float()
