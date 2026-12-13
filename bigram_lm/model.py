"""Unigram, bigram (MLE dan Laplace), serta generasi teks."""

import random
from collections import Counter, defaultdict

from bigram_lm.preprocess import END, START


class Unigram:
    def __init__(self, sentences):
        self.counts = Counter(word for tokens in sentences for word in tokens[1:])
        self.total = sum(self.counts.values())

    def prob(self, word, prev=None):
        # prev diabaikan: unigram tidak melihat kata sebelumnya
        return self.counts[word] / self.total


class Bigram:
    def __init__(self, sentences, vocab):
        self.vocab = sorted(vocab)
        self.counts = Counter(pair for tokens in sentences for pair in zip(tokens, tokens[1:]))
        self.context = Counter()
        self.next = defaultdict(Counter)
        for (prev, word), count in self.counts.items():
            self.context[prev] += count
            self.next[prev][word] = count

    def mle(self, word, prev):
        if self.context[prev] == 0:
            return 0.0
        return self.counts[prev, word] / self.context[prev]

    def laplace(self, word, prev, k=1):
        # k=1 adalah Add-1 (Laplace); k < 1 adalah Add-k
        return (self.counts[prev, word] + k) / (self.context[prev] + k * len(self.vocab))


def generate(model, smooth=False, max_words=None, rng=None):
    rng = rng or random.Random()
    words, prev = [], START
    while max_words is None or len(words) < max_words:
        if smooth:
            candidates = model.vocab
            weights = [model.laplace(word, prev) for word in candidates]
        else:
            candidates = list(model.next[prev])
            weights = list(model.next[prev].values())
        word = rng.choices(candidates, weights)[0]
        if word == END:
            break
        words.append(word)
        prev = word
    return " ".join(words)
