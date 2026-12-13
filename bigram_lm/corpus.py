"""Mengambil artikel Wikipedia Bahasa Indonesia, memecahnya per kalimat, dan membagi data latih/uji.

Jalankan `python -m bigram_lm.corpus` untuk membuat ulang data/korpus.txt.
"""

import csv
import json
import random
import re
import time
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request, urlopen

API = "https://id.wikipedia.org/w/api.php"
DATA = Path(__file__).resolve().parent.parent / "data"
RAW = DATA / "raw"

ARTICLES = [
    "Indonesia",
    "Sejarah Indonesia",
    "Jakarta",
    "Bahasa Indonesia",
    "Candi Borobudur",
    "Soekarno",
    "Mohammad Hatta",
    "Majapahit",
    "Sriwijaya",
    "Batik",
    "Rendang",
    "Bali",
    "Gunung Merapi",
    "Komodo",
]

# Bagian akhir artikel yang isinya daftar, bukan kalimat
END_SECTIONS = {"referensi", "catatan", "daftar pustaka", "bacaan lanjutan", "pranala luar", "lihat pula", "rujukan"}

# Singkatan yang titiknya bukan akhir kalimat
ABBREVIATIONS = {"dr", "prof", "ir", "drs", "h", "hj", "st", "no", "jl", "dll", "dsb", "dkk", "tn", "ny", "sdr", "km", "m"}


def fetch(title):
    # Artikel yang sudah diunduh dipakai ulang agar tidak membebani server Wikipedia
    cache = RAW / f"{title}.json"
    if cache.exists():
        return json.loads(cache.read_text(encoding="utf-8"))

    params = {
        "action": "query",
        "format": "json",
        "formatversion": 2,
        "redirects": 1,
        "prop": "extracts|revisions",
        "explaintext": 1,
        "rvprop": "ids|timestamp",
        "titles": title,
    }
    request = Request(f"{API}?{urlencode(params)}", headers={"User-Agent": "bigram-lm-coursework/1.0"})
    with urlopen(request, timeout=30) as response:
        page = json.load(response)["query"]["pages"][0]

    revision = page["revisions"][0]
    article = {
        "title": page["title"],
        "text": page["extract"],
        "revid": revision["revid"],
        "timestamp": revision["timestamp"],
    }
    cache.write_text(json.dumps(article, ensure_ascii=False), encoding="utf-8")
    time.sleep(3)
    return article


def split_sentences(text):
    sentences = []
    for line in text.splitlines():
        line = line.strip()
        if line.startswith("=="):
            if line.strip("= ").lower() in END_SECTIONS:
                break
            continue
        if not line:
            continue

        buffer = ""
        for part in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"“(])", line):
            buffer = f"{buffer} {part}".strip()
            last_word = buffer.rstrip(".").split()[-1].lower()
            if last_word not in ABBREVIATIONS and not re.fullmatch(r"[a-z]", last_word):
                sentences.append(buffer)
                buffer = ""
        if buffer:
            sentences.append(buffer)
    return sentences


def keep(sentence):
    return 5 <= len(sentence.split()) <= 60 and sentence[-1] in ".!?"


def collect():
    RAW.mkdir(parents=True, exist_ok=True)
    sentences, sources = [], []
    for title in ARTICLES:
        article = fetch(title)
        found = [s for s in split_sentences(article["text"]) if keep(s)]
        sentences.extend(found)
        sources.append({
            "title": article["title"],
            "revid": article["revid"],
            "timestamp": article["timestamp"],
            "sentences": len(found),
            "url": f"https://id.wikipedia.org/w/index.php?title={article['title'].replace(' ', '_')}&oldid={article['revid']}",
        })
        print(f"{article['title']}: {len(found)} kalimat")

    # Kalimat kembar (mis. kutipan berulang) cukup disimpan sekali
    sentences = list(dict.fromkeys(sentences))
    (DATA / "korpus.txt").write_text("\n".join(sentences) + "\n", encoding="utf-8")
    with open(DATA / "sumber.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=sources[0].keys())
        writer.writeheader()
        writer.writerows(sources)
    print(f"Total: {len(sentences)} kalimat unik")


def load_corpus(path=DATA / "korpus.txt"):
    with open(path, encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]


def load_sources(path=DATA / "sumber.csv"):
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def split_data(sentences, test_size=0.2, seed=42):
    shuffled = list(sentences)
    random.Random(seed).shuffle(shuffled)
    cut = round(len(shuffled) * (1 - test_size))
    return shuffled[:cut], shuffled[cut:]


if __name__ == "__main__":
    collect()
