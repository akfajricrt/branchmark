# Shrimp VLM Benchmark — ShrimpCoT Framework

Benchmarking Vision-Language Models (Claude, Gemini, DeepSeek) untuk 
deteksi penyakit udang secara zero-shot.

## Quick Start (4 langkah)

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Setup API keys
cp .env.example .env
# Edit .env → isi dengan API key kamu

# 3. Jalankan benchmark (download dataset + kirim ke 3 API)
python benchmark.py

# 4. Analisis hasil + generate chart
python analyze.py
python visualize.py
```

## Struktur Project

```
shrimp-vlm-benchmark/
├── benchmark.py          # Script utama: download dataset + benchmark 3 model
├── analyze.py            # Analisis statistik: accuracy, kappa, confusion matrix
├── visualize.py          # Generate chart untuk paper
├── requirements.txt      # Dependencies
├── .env.example          # Template API keys
├── .env                  # API keys kamu (JANGAN commit ke git)
│
├── dataset/              # (auto-generated)
│   ├── Healthy/          # Gambar udang sehat
│   ├── Black_Gill/       # Gambar Black Gill
│   ├── WSSV/             # Gambar WSSV
│   ├── BG_WSSV/          # Gambar co-infection
│   ├── adversarial/      # Gambar blur + gelap (opsional)
│   └── ground_truth.csv  # Label asli dari dataset
│
├── results/              # (auto-generated)
│   ├── raw_results.csv   # 900+ baris hasil mentah
│   ├── analysis/         # Tabel statistik
│   │   ├── overall_comparison.csv
│   │   ├── prompt_level_comparison.csv
│   │   ├── per_class_metrics.csv
│   │   ├── confusion_matrix_*.csv
│   │   ├── error_analysis.csv
│   │   └── final_weighted_scores.csv
│   └── charts/           # Visualisasi untuk paper
│       ├── overall_accuracy.png
│       ├── prompt_level_comparison.png
│       ├── per_class_f1_heatmap.png
│       ├── confusion_matrices.png
│       ├── response_time_boxplot.png
│       ├── radar_weighted_scores.png
│       └── error_rate_by_class.png
│
└── field_data/           # (manual) Gambar dari tambak kamu
    └── *.jpg
```

## Opsi Command Line

### benchmark.py

```bash
# Jalankan semua (default: 50 gambar/kelas, 3 model, 3 prompt level, 3 repetisi)
python benchmark.py

# Test dulu dengan 5 gambar per kelas, 1 model, 1 prompt level
python benchmark.py --samples 5 --models claude --prompts L1_zeroshot --reps 1

# Jalankan dengan adversarial test
python benchmark.py --adversarial

# Skip download (kalau dataset sudah ada)
python benchmark.py --skip-download

# Custom delay antar request (untuk hindari rate limit)
python benchmark.py --delay 2.0
```

### analyze.py

```bash
# Analisis hasil utama
python analyze.py --input results/raw_results.csv

# Analisis adversarial
python analyze.py --input results/raw_results_adversarial.csv --output results/analysis_adversarial
```

## ShrimpCoT Framework (3 Level Prompt)

| Level | Nama | Deskripsi |
|-------|------|-----------|
| L1 | Zero-shot | Prompt langsung tanpa bantuan apapun |
| L2 | Domain-guided | Prompt + pengetahuan penyakit udang |
| L3 | Few-shot CoT | Prompt + contoh per kelas + step-by-step reasoning |

Ini adalah kontribusi metodologis utama paper — bukan sekadar benchmark, 
tapi framework prompting bertingkat khusus akuakultur.

## Estimasi Biaya & Waktu

| Model | Biaya ~200 gambar x 3 level x 3 rep | Waktu |
|-------|--------------------------------------|-------|
| Claude Sonnet 4.5 | ~$20-25 | ~2 jam |
| Gemini 2.0 Flash | ~$2-5 (atau gratis free tier) | ~1 jam |
| DeepSeek-V3 | ~$5-10 | ~2 jam |
| **Total** | **~$30-40** | **~5 jam** |

## Tips

1. **Test kecil dulu** — Jalankan `--samples 5 --reps 1` untuk pastikan semua API berfungsi
2. **Simpan raw response** — Semua respons mentah tersimpan di CSV untuk audit
3. **Catat versi model** — Script otomatis mencatat model_id untuk reproducibility
4. **Rate limit** — Gunakan `--delay 2.0` jika ada error rate limit
5. **Resume** — Jika terputus, hasil yang sudah ada tersimpan (script append, bukan overwrite)

## Untuk Paper

Script ini menghasilkan semua yang kamu butuhkan untuk paper:
- Tabel perbandingan overall → Table 1
- Tabel per prompt level → Table 2 
- Per-class metrics → Table 3
- Confusion matrices → Figure 2
- Radar chart → Figure 3
- Error analysis → Discussion section

Semua output sudah dalam format CSV yang bisa langsung di-copy ke Word/LaTeX.

## Sitasi Dataset

```bibtex
@article{ShrimpDiseaseBD2025,
  author = {Sijon Chisty Saon},
  title = {ShrimpDiseaseBD: An image dataset for detecting shrimp diseases},
  journal = {Data in Brief},
  year = {2025},
  publisher = {Elsevier}
}
```
