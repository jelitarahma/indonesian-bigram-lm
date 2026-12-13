"""Menjalankan seluruh tahap tugas dan menampilkan hasilnya di terminal."""

import argparse
import random
import sys
from contextlib import redirect_stdout
from functools import partial

from bigram_lm.corpus import load_corpus, load_sources, split_data
from bigram_lm.metrics import compare, evaluate, perplexity, scramble, unseen_pairs
from bigram_lm.model import Bigram, Unigram, generate
from bigram_lm.preprocess import END, UNK, build_vocab, clean, mark_unknown, tokenize

SEED = 42
EXAMPLE = "Spanyol mendirikan pos di Manado."


def title(text):
    print(f"\n{'=' * 70}\n{text}\n{'=' * 70}")


def show_corpus(corpus):
    title("1. Korpus")
    print(f"Jumlah kalimat: {len(corpus)}\n")
    for source in load_sources():
        print(f"{source['title']:<32} {source['sentences']:>4} kalimat")


def show_preprocessing(corpus):
    title("2. Preprocessing")
    sample = next(s for s in corpus if any(c.isdigit() for c in s) and len(s) < 140)
    print("Asli   :", sample)
    print("Bersih :", clean(sample))
    print("Token  :", tokenize(sample))


def show_split(train, test):
    title("3. Data latih dan data uji (80:20)")
    print(f"Data latih: {len(train)} kalimat, {sum(len(t) - 1 for t in train)} token")
    print(f"Data uji  : {len(test)} kalimat, {sum(len(t) - 1 for t in test)} token")


def show_vocab(train, test, vocab):
    title("4. Kosakata dan <UNK>")
    types = {w for tokens in train for w in tokens[1:]}
    test_words = [w for tokens in mark_unknown(test, vocab) for w in tokens[1:]]
    print(f"Tipe kata di data latih  : {len(types)}")
    print(f"Ukuran kosakata |V|      : {len(vocab)} (termasuk <END> dan <UNK>)")
    print(f"Token uji yang jadi <UNK>: {test_words.count(UNK) / len(test_words):.2%}")


def show_counts(bigram):
    title("5. Frekuensi bigram")
    print(f"Jumlah bigram unik: {len(bigram.counts)}\n")
    for (prev, word), count in bigram.counts.most_common(10):
        print(f"{prev:>10} -> {word:<12} {count}")


def show_probabilities(bigram, prev="kerajaan", unseen_word="rendang"):
    title("6. Probabilitas MLE dan Laplace")
    print(f"C({prev}) = {bigram.context[prev]}, |V| = {len(bigram.vocab)}\n")
    words = [word for word, _ in bigram.next[prev].most_common(5)] + [unseen_word]
    for word in words:
        print(f"P({word:<10}| {prev}) C={bigram.counts[prev, word]:<3} "
              f"MLE={bigram.mle(word, prev):.4f}  Laplace={bigram.laplace(word, prev):.4f}")


def show_generation(bigram, train):
    title("7. Generasi teks")
    longest = max(len(tokens) - 2 for tokens in train)
    rng = random.Random(SEED)

    print("Bigram MLE (berhenti saat <END> terpilih):")
    for _ in range(5):
        print("-", generate(bigram, rng=rng))

    print(f"\nBigram Laplace (dibatasi {longest} kata, panjang kalimat terpanjang di data latih):")
    for _ in range(3):
        text = generate(bigram, smooth=True, max_words=longest, rng=rng)
        stop = "batas kata" if len(text.split()) == longest else "<END>"
        print(f"- [{stop:<10}] {text}")

    # Statistik pendukung memakai rng terpisah agar contoh kalimat di atas tidak berubah
    stats_rng = random.Random(SEED)
    lengths = [len(generate(bigram, rng=stats_rng).split()) for _ in range(1000)]
    avg_train = sum(len(tokens) - 2 for tokens in train) / len(train)
    print(f"\nRata-rata panjang 1000 kalimat MLE: {sum(lengths) / len(lengths):.2f} kata "
          f"(rata-rata data latih: {avg_train:.2f} kata)")
    total = sum(bigram.context.values())
    for name, prob in [("MLE", bigram.mle), ("Laplace", bigram.laplace)]:
        p_end = sum(count * prob(END, prev) for prev, count in bigram.context.items()) / total
        print(f"Rata-rata P(<END> | kata sebelumnya), {name:<7}: {p_end:.4f}")


def show_perplexity(unigram, bigram, test):
    title("8. Perplexity pada data uji")
    results = {
        "Unigram": perplexity(unigram.prob, test),
        "Bigram tanpa smoothing": perplexity(bigram.mle, test),
        "Bigram + Laplace": perplexity(bigram.laplace, test),
    }
    for name, pp in results.items():
        print(f"{name:<24} {pp:>10,.2f}")

    unseen, total = unseen_pairs(bigram, test)
    print(f"\nBigram uji yang tidak ada di data latih: {unseen} dari {total} ({unseen / total:.2%})")

    print("\nAdd-k (Laplace adalah k = 1):")
    for k in [1, 0.1, 0.01, 0.001]:
        print(f"k = {k:<6} perplexity = {perplexity(partial(bigram.laplace, k=k), test):>9,.2f}")


def show_corpus_size(train, test):
    title("9. Pengaruh ukuran korpus (kosakata dikunci dari 250 kalimat pertama)")
    vocab = build_vocab(train[:250])
    print(f"{'Kalimat':>8} {'|V|':>6} {'Unigram':>9} {'Bigram':>8} {'Laplace':>9} {'Unseen':>8}")
    for size in [250, 500, 1000, 2000, len(train)]:
        r = evaluate(train[:size], test, vocab)
        print(f"{size:>8} {r['vocab']:>6} {r['unigram']:>9.2f} {r['bigram_mle']:>8} "
              f"{r['bigram_laplace']:>9.2f} {r['unseen']:>8.2%}")


def show_min_count(train, test):
    title("10. Pengaruh ambang <UNK> (min_count)")
    print(f"{'min_count':>9} {'|V|':>6} {'Unigram':>9} {'Laplace':>9}")
    for min_count in [1, 2, 5, 10]:
        r = evaluate(train, test, build_vocab(train, min_count))
        print(f"{min_count:>9} {r['vocab']:>6} {r['unigram']:>9.2f} {r['bigram_laplace']:>9.2f}")


def show_scenarios(unigram, bigram, test, test_raw):
    title("11. Analisis komparatif: Skenario A (urutan asli) vs Skenario B (urutan diacak)")
    rng = random.Random(SEED)
    scrambled = [scramble(tokens, rng) for tokens in test]
    models = {
        "Unigram": unigram.prob,
        "Bigram tanpa smoothing": bigram.mle,
        "Bigram + Laplace": bigram.laplace,
    }

    i = test_raw.index(EXAMPLE)
    print(f"Contoh kalimat uji: {EXAMPLE}")
    print("A:", " ".join(test[i][1:-1]))
    print("B:", " ".join(scrambled[i][1:-1]))
    print(f"\n{'Model':<24} {'PP A':>10} {'PP B':>10}")
    for name, prob in models.items():
        print(f"{name:<24} {perplexity(prob, [test[i]]):>10,.2f} {perplexity(prob, [scrambled[i]]):>10,.2f}")

    print(f"\nSeluruh data uji ({len(test)} kalimat):")
    print(f"{'Model':<24} {'PP A':>10} {'PP B':>10} {'A lebih baik':>13} {'Sama':>6} {'B lebih baik':>13}")
    for name, prob in models.items():
        a_better, tie, b_better = compare(prob, test, scrambled)
        print(f"{name:<24} {perplexity(prob, test):>10,.2f} {perplexity(prob, scrambled):>10,.2f} "
              f"{a_better:>13} {tie:>6} {b_better:>13}")


def run():
    corpus = load_corpus()
    train_raw, test_raw = split_data(corpus, test_size=0.2, seed=SEED)
    train = [tokenize(s) for s in train_raw]
    test = [tokenize(s) for s in test_raw]

    vocab = build_vocab(train, min_count=2)
    train_unk, test_unk = mark_unknown(train, vocab), mark_unknown(test, vocab)
    unigram, bigram = Unigram(train_unk), Bigram(train_unk, vocab)

    show_corpus(corpus)
    show_preprocessing(corpus)
    show_split(train, test)
    show_vocab(train, test, vocab)
    show_counts(bigram)
    show_probabilities(bigram)
    show_generation(bigram, train)
    show_perplexity(unigram, bigram, test_unk)
    show_corpus_size(train, test)
    show_min_count(train, test)
    show_scenarios(unigram, bigram, test_unk, test_raw)


def main():
    parser = argparse.ArgumentParser(description="Bigram language model Bahasa Indonesia")
    parser.add_argument("--save", metavar="FILE", help="simpan hasil ke file (UTF-8)")
    args = parser.parse_args()

    if args.save:
        # Ditulis langsung oleh Python agar "²" dan karakter lain tidak rusak oleh shell
        with open(args.save, "w", encoding="utf-8") as f, redirect_stdout(f):
            run()
        print(f"Hasil disimpan di {args.save}")
    else:
        sys.stdout.reconfigure(encoding="utf-8")
        run()


if __name__ == "__main__":
    main()
