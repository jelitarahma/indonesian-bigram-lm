import math

import pytest

from bigram_lm.metrics import perplexity, unseen_pairs
from bigram_lm.preprocess import tokenize


def test_perplexity_matches_hand_count(bigram):
    # P(saya|START)=3/4, P(makan|saya)=2/3, P(nasi|makan)=2/3, P(END|nasi)=1/2
    expected = (3 / 4 * 2 / 3 * 2 / 3 * 1 / 2) ** (-1 / 4)
    assert perplexity(bigram.mle, [tokenize("saya makan nasi")]) == pytest.approx(expected)


def test_perplexity_is_infinite_on_unseen_pair(bigram):
    assert perplexity(bigram.mle, [tokenize("saya teh")]) == math.inf


def test_unseen_pairs(bigram):
    # (saya, teh) dan (teh, END) tidak ada di data latih
    assert unseen_pairs(bigram, [tokenize("saya teh")]) == (2, 3)
