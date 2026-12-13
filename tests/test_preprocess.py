from bigram_lm.preprocess import END, START, UNK, build_vocab, clean, mark_unknown, tokenize


def test_clean_removes_non_alphabet():
    assert clean("Harga Rp150.000, naik 10%!") == "harga rp naik"
    assert clean("Café  Ā") == "cafe a"


def test_tokenize_adds_bounds():
    assert tokenize("Saya makan.") == [START, "saya", "makan", END]


def test_rare_words_become_unk(sentences):
    vocab = build_vocab(sentences, min_count=2)
    assert "teh" not in vocab and START not in vocab and UNK in vocab
    assert mark_unknown([tokenize("saya minum teh")], vocab)[0] == [START, "saya", UNK, UNK, END]
