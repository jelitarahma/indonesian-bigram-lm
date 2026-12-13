import random

import pytest

from bigram_lm.model import Unigram, generate
from bigram_lm.preprocess import END, START


def test_mle_matches_hand_count(bigram):
    # "saya" muncul 3 kali, 2 di antaranya diikuti "makan"
    assert bigram.mle("makan", "saya") == pytest.approx(2 / 3)
    assert bigram.mle("teh", "makan") == 0


def test_laplace_sums_to_one(bigram, vocab):
    assert bigram.laplace("makan", "saya") == pytest.approx((2 + 1) / (3 + len(vocab)))
    assert sum(bigram.laplace(w, "saya") for w in vocab) == pytest.approx(1)


def test_unigram_sums_to_one(train):
    unigram = Unigram(train)
    assert sum(unigram.prob(w) for w in unigram.counts) == pytest.approx(1)


def test_generate_stays_within_known_pairs(bigram):
    sentence = generate(bigram, rng=random.Random(0))
    tokens = [START, *sentence.split(), END]
    assert all(pair in bigram.counts for pair in zip(tokens, tokens[1:]))


def test_generate_respects_max_words(bigram):
    assert len(generate(bigram, smooth=True, max_words=3, rng=random.Random(0)).split()) <= 3
