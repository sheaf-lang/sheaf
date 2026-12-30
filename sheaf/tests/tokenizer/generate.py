"""Builds the tokenizer conformance fixtures with Hugging Face `tokenizers`.

Tests only read the generated files. Run this script again after changing the
cases or the tokenizers:

    python sheaf/tests/tokenizer/generate.py

It can also record the expected outputs of any existing tokenizer, for a
local check against a real checkpoint:

    python sheaf/tests/tokenizer/generate.py --tokenizer path/to/tokenizer.json \
        --name gemma --out /tmp/conformance

Then run the tokenizer tests with SHEAF_TOKENIZER_CONFORMANCE=/tmp/conformance.
"""

import argparse
import json
from pathlib import Path

from tokenizers import Tokenizer, decoders, models, normalizers, pre_tokenizers, processors, trainers

HERE = Path(__file__).resolve().parent

CORPUS = [
    "The quick brown fox jumps over the lazy dog. It was the best of times, it was the worst of times.",
    "Le cœur a ses raisons que la raison ne connaît point. Où est la bibliothèque ? Ça va très bien, merci.",
    "Zwölf Boxkämpfer jagen Viktor quer über den großen Sylter Deich. Grüße aus München!",
    "日本語のテキストも少し入れておきます。東京は大きな都市です。",
    "Привет, мир! Как дела? Всё хорошо.",
    "def tokenize(text):\n    return [ord(c) for c in text]  # 42 items\n\tif x >= 10:\n\t\tprint(x)",
    "Numbers like 3.14159, 2048 and 1,000,000 appear in prose; so do dates such as 2026-12-27.",
    "Emoji 🙂 and 👍🏽 show up in chat logs, sometimes with 🇫🇷 flags or 👨‍👩‍👧 families.",
    "مرحبا بالعالم. नमस्ते दुनिया. สวัสดีชาวโลก",
]

CASES = [
    "",
    " ",
    "   ",
    "hello",
    " hello",
    "hello ",
    "  hello   world  ",
    "Hello, World!",
    "line one\nline two\n\nline four",
    "windows\r\nline endings\r\n",
    "tabs\tand\t\tmore tabs",
    "non\u00a0breaking\u00a0space",
    "ideographic\u3000space",
    "zero\u200bwidth",
    "café",
    "cafe\u0301",
    "Ünïcödé àccénts",
    "日本語のテキスト",
    "Привет мир",
    "مرحبا بالعالم",
    "नमस्ते",
    "🙂",
    "👍🏽",
    "🇫🇷",
    "👨‍👩‍👧",
    "𝔘𝔫𝔦𝔠𝔬𝔡𝔢 𝟙𝟚𝟛",
    "\ufffd",
    "x\u0000y",
    "3.14159 + 2048 = 1,000,000",
    "def f(x):\n    return x * 2  # comment",
    "!!!???...,,,;;;",
    "SPECIAL",
    "a SPECIAL b",
    "SPECIALSPECIAL",
    "wordSPECIALword",
    "PARTIAL",
    "The quick brown fox jumps over the lazy dog. Le cœur a ses raisons. Zwölf Boxkämpfer. 日本語。 🙂",
]


def byte_tokens():
    return [f"<0x{b:02X}>" for b in range(256)]


def with_byte_fallback(tokenizer):
    """Adds the 256 byte tokens that byte fallback needs to a trained BPE."""
    data = json.loads(tokenizer.to_str())
    vocab = data["model"]["vocab"]
    for token in byte_tokens():
        if token not in vocab:
            vocab[token] = len(vocab)
    data["model"]["byte_fallback"] = True
    return Tokenizer.from_str(json.dumps(data))


def train(tokenizer, trainer):
    tokenizer.train_from_iterator(CORPUS * 4, trainer=trainer)
    return tokenizer


def bpe_byte_level():
    """GPT-2, Llama 3 and Qwen style."""
    specials = ["<|begin_of_text|>", "<|end_of_text|>", "<|eot_id|>"]
    tokenizer = Tokenizer(models.BPE())
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    train(tokenizer, trainers.BpeTrainer(
        vocab_size=600, special_tokens=specials,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
    tokenizer.post_processor = processors.TemplateProcessing(
        single="<|begin_of_text|> $A", pair="<|begin_of_text|> $A $B",
        special_tokens=[("<|begin_of_text|>", tokenizer.token_to_id("<|begin_of_text|>"))])
    return tokenizer, {"SPECIAL": "<|eot_id|>", "PARTIAL": "<|eot"}


def bpe_byte_fallback():
    """SentencePiece-style BPE where spaces become U+2581 and unknown
    characters fall back to bytes, as in Gemma."""
    specials = ["<pad>", "<eos>", "<bos>", "<unk>", "<start_of_turn>", "<end_of_turn>"]
    tokenizer = Tokenizer(models.BPE(unk_token="<unk>", fuse_unk=True))
    tokenizer.normalizer = normalizers.Replace(" ", "\u2581")
    train(tokenizer, trainers.BpeTrainer(vocab_size=500, special_tokens=specials, limit_alphabet=120))
    tokenizer = with_byte_fallback(tokenizer)
    tokenizer.decoder = decoders.Sequence([
        decoders.Replace("\u2581", " "), decoders.ByteFallback(), decoders.Fuse()])
    tokenizer.post_processor = processors.TemplateProcessing(
        single="<bos> $A", pair="<bos> $A $B",
        special_tokens=[("<bos>", tokenizer.token_to_id("<bos>"))])
    return tokenizer, {"SPECIAL": "<end_of_turn>", "PARTIAL": "<end_of"}


def bpe_dummy_prefix():
    """Llama 2 and Mistral style: a U+2581 prefix, byte fallback, and a
    decoder that removes the leading space."""
    specials = ["<unk>", "<s>", "</s>"]
    tokenizer = Tokenizer(models.BPE(unk_token="<unk>", fuse_unk=True))
    tokenizer.normalizer = normalizers.Sequence([
        normalizers.Prepend("\u2581"), normalizers.Replace(" ", "\u2581")])
    train(tokenizer, trainers.BpeTrainer(vocab_size=500, special_tokens=specials, limit_alphabet=120))
    tokenizer = with_byte_fallback(tokenizer)
    tokenizer.decoder = decoders.Sequence([
        decoders.Replace("\u2581", " "), decoders.ByteFallback(), decoders.Fuse(),
        decoders.Strip(" ", 1, 0)])
    tokenizer.post_processor = processors.TemplateProcessing(
        single="<s> $A", pair="<s> $A $B",
        special_tokens=[("<s>", tokenizer.token_to_id("<s>"))])
    return tokenizer, {"SPECIAL": "</s>", "PARTIAL": "</"}


def unigram_metaspace():
    """T5 and XLNet style."""
    specials = ["<pad>", "</s>", "<unk>"]
    tokenizer = Tokenizer(models.Unigram())
    tokenizer.pre_tokenizer = pre_tokenizers.Metaspace()
    tokenizer.decoder = decoders.Metaspace()
    train(tokenizer, trainers.UnigramTrainer(
        vocab_size=400, special_tokens=specials, unk_token="<unk>"))
    tokenizer.post_processor = processors.TemplateProcessing(
        single="$A </s>", pair="$A </s> $B </s>",
        special_tokens=[("</s>", tokenizer.token_to_id("</s>"))])
    return tokenizer, {"SPECIAL": "</s>", "PARTIAL": "</"}


def wordpiece_bert():
    """BERT uncased style, with [CLS] and [SEP] around the text."""
    specials = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"]
    tokenizer = Tokenizer(models.WordPiece(unk_token="[UNK]"))
    tokenizer.normalizer = normalizers.BertNormalizer(lowercase=True)
    tokenizer.pre_tokenizer = pre_tokenizers.BertPreTokenizer()
    tokenizer.decoder = decoders.WordPiece()
    train(tokenizer, trainers.WordPieceTrainer(vocab_size=500, special_tokens=specials))
    tokenizer.post_processor = processors.TemplateProcessing(
        single="[CLS] $A [SEP]", pair="[CLS] $A [SEP] $B [SEP]",
        special_tokens=[("[CLS]", tokenizer.token_to_id("[CLS]")),
                        ("[SEP]", tokenizer.token_to_id("[SEP]"))])
    return tokenizer, {"SPECIAL": "[MASK]", "PARTIAL": "[MAS"}


FAMILIES = {
    "bpe-byte-level": bpe_byte_level,
    "bpe-byte-fallback": bpe_byte_fallback,
    "bpe-dummy-prefix": bpe_dummy_prefix,
    "unigram-metaspace": unigram_metaspace,
    "wordpiece-bert": wordpiece_bert,
}


def specials_of(tokenizer):
    return sorted(t.content for t in tokenizer.get_added_tokens_decoder().values() if t.special)


def expectations(tokenizer, names):
    def substitute(text):
        for marker, token in names.items():
            text = text.replace(marker, token)
        return text

    cases = []
    for template in CASES:
        text = substitute(template)
        with_specials = tokenizer.encode(text).ids
        without = tokenizer.encode(text, add_special_tokens=False).ids
        tokenizer.encode_special_tokens = True
        split = tokenizer.encode(text, add_special_tokens=False).ids
        tokenizer.encode_special_tokens = False
        cases.append({
            "text": text,
            "ids": with_specials,
            "ids_without_special_tokens": without,
            "ids_split_special_tokens": split,
            "decoded": tokenizer.decode(with_specials, skip_special_tokens=False),
            "decoded_skip_special_tokens": tokenizer.decode(with_specials, skip_special_tokens=True),
        })
    size = tokenizer.get_vocab_size(with_added_tokens=True)
    single = [tokenizer.decode([i], skip_special_tokens=False) for i in range(size)]
    lookups = {token: tokenizer.token_to_id(token) for token in specials_of(tokenizer)}
    return {"vocab_size": size, "cases": cases, "single_token_decode": single, "token_ids": lookups}


COMPACT_PATHS = {
    ("model", "vocab"),
    ("model", "merges"),
}
COMPACT_OBJECT_PATHS = {
    ("cases",),
    ("added_tokens",),
    ("post_processor", "single"),
    ("post_processor", "pair"),
}


def inline_json(value):
    return json.dumps(value, ensure_ascii=False, separators=(", ", ": "))


def format_json(value, level=0, path=()):
    """Keeps the structure readable while compacting large data tables."""
    if isinstance(value, dict):
        if not value or path in COMPACT_PATHS or path in COMPACT_OBJECT_PATHS:
            return inline_json(value)
        lines = ["{"]
        for index, (key, item) in enumerate(value.items()):
            rendered = format_json(item, level + 1, path + (key,))
            comma = "," if index + 1 < len(value) else ""
            lines.append(
                " " * ((level + 1) * 2) + inline_json(key) + ": " + rendered + comma)
        lines.append(" " * (level * 2) + "}")
        return "\n".join(lines)
    if isinstance(value, list):
        if (not value or path in COMPACT_PATHS or
                all(not isinstance(item, (dict, list)) for item in value)):
            return inline_json(value)
        lines = ["["]
        for index, item in enumerate(value):
            rendered = format_json(item, level + 1, path)
            comma = "," if index + 1 < len(value) else ""
            lines.append(" " * ((level + 1) * 2) + rendered + comma)
        lines.append(" " * (level * 2) + "]")
        return "\n".join(lines)
    return inline_json(value)


def write(out, name, tokenizer, names):
    out.mkdir(parents=True, exist_ok=True)
    tokenizer_data = json.loads(tokenizer.to_str())
    tokenizer_path = out / f"{name}.tokenizer.json"
    tokenizer_path.write_text(format_json(tokenizer_data) + "\n", encoding="utf-8")
    expected = expectations(tokenizer, names)
    expected_path = out / f"{name}.expected.json"
    expected_path.write_text(format_json(expected) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tokenizer", type=Path, help="record an existing tokenizer.json instead")
    parser.add_argument("--name", help="fixture name for --tokenizer")
    parser.add_argument("--special", help="special token used by the SPECIAL cases")
    parser.add_argument("--out", type=Path, default=HERE)
    args = parser.parse_args()
    if args.tokenizer:
        tokenizer = Tokenizer.from_file(str(args.tokenizer))
        special = args.special or specials_of(tokenizer)[0]
        write(args.out, args.name or args.tokenizer.parent.name, tokenizer,
              {"SPECIAL": special, "PARTIAL": special[:-2]})
        return
    for name, build in FAMILIES.items():
        tokenizer, names = build()
        write(args.out, name, tokenizer, names)


if __name__ == "__main__":
    main()
