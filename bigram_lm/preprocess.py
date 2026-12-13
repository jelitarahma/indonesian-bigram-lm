"""Lowercasing, pembersihan non-alfabet, tokenisasi, dan kosakata."""

import re
import unicodedata
from collections import Counter

START, END, UNK = "<START>", "<END>", "<UNK>"


def clean(text):
    # Huruf beraksen (é, ā) diubah ke huruf dasarnya dulu supaya tidak ikut terhapus
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z]+", " ", text.lower()).strip()

def tokenize(sentence):
    return [START, *clean(sentence).split(), END]

def build_vocab(sentences, min_count=2):
    # <START> hanya jadi konteks, tidak pernah ditebak, jadi tidak masuk kosakata
    counts = Counter(word for tokens in sentences for word in tokens[1:])
    return {word for word, count in counts.items() if count >= min_count} | {UNK}

def mark_unknown(sentences, vocab):
    return [[w if w in vocab or w == START else UNK for w in tokens] for tokens in sentences]
