"""Perplexity dan ringkasan evaluasi."""

import math

from bigram_lm.model import Bigram, Unigram
from bigram_lm.preprocess import mark_unknown


def perplexity(prob, sentences):
    log_sum, n = 0.0, 0
    for tokens in sentences:
        for prev, word in zip(tokens, tokens[1:]):
            p = prob(word, prev)
            # Satu peluang nol membuat log tidak terdefinisi, perplexity langsung tak hingga
            if p == 0:
                return math.inf
            log_sum += math.log(p)
            n += 1
    return math.exp(-log_sum / n)


def scramble(tokens, rng):
    # Acak urutan kata di antara <START> dan <END>; kata dan jumlahnya tetap sama
    words = tokens[1:-1]
    shuffled = list(words)
    while len(set(words)) > 1 and shuffled == words:
        rng.shuffle(shuffled)
    return [tokens[0], *shuffled, tokens[-1]]


def compare(prob, original, scrambled):
    # Hitung berapa kalimat yang perplexity-nya lebih rendah pada urutan asli (A) atau acak (B)
    a_better = tie = b_better = 0
    for a, b in zip(original, scrambled):
        pa, pb = perplexity(prob, [a]), perplexity(prob, [b])
        if pa == pb or math.isclose(pa, pb):
            tie += 1
        elif pa < pb:
            a_better += 1
        else:
            b_better += 1
    return a_better, tie, b_better


def unseen_pairs(model, sentences):
    pairs = [pair for tokens in sentences for pair in zip(tokens, tokens[1:])]
    unseen = sum(1 for pair in pairs if pair not in model.counts)
    return unseen, len(pairs)


def evaluate(train, test, vocab):
    train, test = mark_unknown(train, vocab), mark_unknown(test, vocab)
    unigram, bigram = Unigram(train), Bigram(train, vocab)
    unseen, total = unseen_pairs(bigram, test)
    return {
        "vocab": len(vocab),
        "unigram": perplexity(unigram.prob, test),
        "bigram_mle": perplexity(bigram.mle, test),
        "bigram_laplace": perplexity(bigram.laplace, test),
        "unseen": unseen / total,
    }
