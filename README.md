# SentiMBG — Flask Sentiment Analysis App


### 1. Install dependensi
```bash
pip install -r requirements.txt
```

### 2. Jalankan server
```bash
python app.py
```

### 3. Buka browser
```
http://localhost:9999
```

---

## Cara Pakai

1. **Halaman Utama** — Upload file CSV hasil crawling Twitter/X
2. File CSV wajib memiliki kolom `full_text`
3. Kolom `label` (opsional) — jika ada, model **Hierarchical SVM** akan dilatih otomatis
4. Tekan **ANALISIS SENTIMEN**

---

## Output

- **Statistik** — jumlah & persentase per kelas (Positif / Netral / Negatif)
- **Bar Chart** — distribusi sentimen horizontal
- **Word Cloud** — kata dominan per kelas sentimen
- **Contoh Tweet** — sampel tweet per kelas

---

## Metode

### Jika CSV memiliki kolom `label`:
**Hierarchical SVM (2 Level)**
- Level 1: Netral vs Opini (binary)
- Level 2: Positif vs Negatif (binary, hanya untuk opini)

### Jika CSV tidak memiliki kolom `label`:
**Lexicon-based** (kamus kata positif/negatif Bahasa Indonesia)

---

## Format CSV yang Didukung

```csv
full_text,label
"Program MBG sangat bermanfaat untuk anak sekolah",positif
"Hari ini pemerintah meluncurkan MBG",netral
"Anggaran MBG tidak transparan",negatif
```

Label yang dikenali: `positif`, `negatif`, `netral` (case-insensitive)
