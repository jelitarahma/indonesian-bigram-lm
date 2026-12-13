import pytest

from bigram_lm.model import Bigram
from bigram_lm.preprocess import build_vocab, mark_unknown, tokenize

CORPUS = [
    "Saya makan nasi.",
    "Saya makan roti!",
    "Saya minum teh, 2 gelas.",
    "Dia makan nasi goreng.",
]


@pytest.fixture
def sentences():
    return [tokenize(s) for s in CORPUS]


@pytest.fixture
def train(sentences):
    return mark_unknown(sentences, build_vocab(sentences, min_count=1))


@pytest.fixture
def vocab(train):
    return build_vocab(train, min_count=1)


@pytest.fixture
def bigram(train, vocab):
    return Bigram(train, vocab)
