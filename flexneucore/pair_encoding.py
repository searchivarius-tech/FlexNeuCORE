"""Preprocessing shared by native rankers and Hugging Face tokenizers."""

PAIR_FIELDS = ("query_tok", "query_mask", "doc_tok", "doc_mask")
PAD_CODE = 1  # Historical FlexNeuART padding ID, independent of the tokenizer.


def fixed_width(ids, length, pad_code=PAD_CODE):
    return [row[:length] + [pad_code] * max(0, length - len(row)) for row in ids]


def fixed_mask(ids, length):
    return [[1.0] * min(length, len(row)) + [0.0] * max(0, length - len(row)) for row in ids]


def encode_pairs(tokenize, queries, documents, query_length, document_length):
    if len(queries) != len(documents):
        raise ValueError("Query and document batches must have equal lengths")
    qids = [tokenize(text) for text in queries]
    dids = [tokenize(text) for text in documents]
    return dict(zip(PAIR_FIELDS, (
        fixed_width(qids, query_length), fixed_mask(qids, query_length),
        fixed_width(dids, document_length), fixed_mask(dids, document_length),
    )))
