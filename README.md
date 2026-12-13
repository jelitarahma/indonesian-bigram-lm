# Indonesian Bigram Language Model

Unigram dan bigram language model Bahasa Indonesia dari nol menggunakan Python standar.

## Instalasi

Butuh Python 3.10 atau lebih baru. Tidak ada library eksternal yang perlu di-install untuk menjalankan program utama.

### 1. Melalui GitHub (`git clone`)

```bash
git clone https://github.com/jelitarahma/indonesian-bigram-lm.git
cd indonesian-bigram-lm
```

### 2. Melalui file ZIP

- Unduh repository sebagai ZIP dari GitHub (`Code` → `Download ZIP`), atau gunakan arsip ZIP yang membungkus folder induk proyek (`tugas_bigram.zip`, bukan file-file proyek yang di-zip terpisah tanpa folder induk).
- Ekstrak file ZIP, lalu masuk ke folder induk hasil ekstrak (folder yang berisi `main.py`, `bigram_lm/`, `data/`, dan `tests/`):

```bash
cd indonesian-bigram-lm-main   # atau cd tugas_bigram
```

## Running

Pastikan terminal sudah berada di folder root proyek (tempat `main.py` berada):

```bash
python main.py                   # menjalankan seluruh tahap dan menampilkan hasilnya
python main.py --save hasil.txt  # menyimpan hasil ke file hasil.txt
```

Gunakan `--save`, bukan `python main.py > hasil.txt`. Di PowerShell Windows, `>` merusak karakter seperti "²".

Di Mac atau Linux, gunakan `python3` sebagai pengganti `python`. Program selesai dalam beberapa detik dan menampilkan 11 bagian hasil, dari korpus sampai analisis komparatif Skenario A dan B.

Test memakai pytest:

```bash
pip install pytest
python -m pytest
```

Korpus di `data/korpus.txt` sudah tersedia. Untuk membuatnya ulang dari teks mentah di `data/raw/`, jalankan `python -m bigram_lm.corpus`. Artikel yang belum ada di `data/raw/` akan diunduh dari Wikipedia.

## Struktur

```
bigram_lm/
  corpus.py       mengambil artikel Wikipedia, memecah kalimat, membagi data latih/uji
  preprocess.py   lowercasing, pembersihan, tokenisasi, kosakata dan <UNK>
  model.py        Unigram, Bigram (MLE, Laplace/Add-k), generasi teks
  metrics.py      perplexity dan ringkasan evaluasi
tests/            test per modul
data/             korpus, daftar sumber, dan teks mentah artikel
main.py           menjalankan seluruh tahap tugas
pyproject.toml    konfigurasi proyek dan pytest
```
