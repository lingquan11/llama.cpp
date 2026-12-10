import json

import pytest

pytest.importorskip("transformers")
pytest.importorskip("tokenizers")

import gguf
from gguf.vocab import LlamaHfVocab


def _write_tokenizer(dir_path, register_in_vocab_added: bool):
    from tokenizers import (
        AddedToken,
        Tokenizer,
        decoders,
        models,
        normalizers,
        pre_tokenizers,
    )

    # "TP53" is part of the base vocab at id 5, like the gene tokens of
    # CellGemma. "<extra_id_0>" is an added token outside the base vocab.
    vocab = {"<unk>": 0, "<s>": 1, "</s>": 2, "T": 3, "P": 4, "TP53": 5, "5": 6, "3": 7, "▁": 8, "A": 9}
    model = models.BPE(vocab=vocab, merges=[], byte_fallback=True, unk_token="<unk>", ignore_merges=False)
    tok = Tokenizer(model)
    tok.normalizer = normalizers.Sequence([])
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, trim_offsets=True, use_regex=True)
    tok.decoder = decoders.Sequence([decoders.ByteLevel(add_prefix_space=False, trim_offsets=True, use_regex=True)])
    tok.add_special_tokens([
        AddedToken("<unk>", special=True),
        AddedToken("<s>", special=True),
        AddedToken("</s>", special=True),
    ])
    if register_in_vocab_added:
        tok.add_tokens([AddedToken("TP53", special=False)])
    tok.add_tokens([AddedToken("<extra_id_0>", special=False)])
    tok.save(str(dir_path / "tokenizer.json"))
    (dir_path / "tokenizer_config.json").write_text(json.dumps({
        "unk_token": "<unk>", "bos_token": "<s>", "eos_token": "</s>",
        "tokenizer_class": "PreTrainedTokenizerFast",
    }))


def test_llama_hf_vocab_in_vocab_added_token_is_user_defined(tmp_path):
    _write_tokenizer(tmp_path, register_in_vocab_added=True)
    vocab = LlamaHfVocab(tmp_path)
    tokens = list(vocab.all_tokens())

    # ids and total size must stay aligned with the HF tokenizer
    assert len(tokens) == vocab.vocab_size == 11
    assert tokens[5][0] == b"TP53"
    assert tokens[5][2] == gguf.TokenType.USER_DEFINED
    # an added token outside the base vocab is still appended at the end
    assert tokens[10][0] == b"<extra_id_0>"
    assert tokens[10][2] == gguf.TokenType.USER_DEFINED
    # special tokens stay CONTROL, plain base tokens stay NORMAL
    assert tokens[0][2] == gguf.TokenType.CONTROL
    assert tokens[3][2] == gguf.TokenType.NORMAL


def test_llama_hf_vocab_base_token_stays_normal_when_not_added(tmp_path):
    _write_tokenizer(tmp_path, register_in_vocab_added=False)
    vocab = LlamaHfVocab(tmp_path)
    tokens = list(vocab.all_tokens())

    assert len(tokens) == vocab.vocab_size == 11
    assert tokens[5][0] == b"TP53"
    assert tokens[5][2] == gguf.TokenType.NORMAL
    assert tokens[10][0] == b"<extra_id_0>"
    assert tokens[10][2] == gguf.TokenType.USER_DEFINED
