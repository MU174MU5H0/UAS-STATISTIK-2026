# Komparasi Waktu Komputasi Operasi Vektor di Python (Topik 03)

![Python](https://img.shields.io/badge/Python-3.13.7-3776AB?logo=python&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-2.4.6-013243?logo=numpy&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-3.1.2-150458?logo=pandas&logoColor=white)
![SciPy](https://img.shields.io/badge/SciPy-1.18.1-8CAAE6?logo=scipy&logoColor=white)
![Matplotlib](https://img.shields.io/badge/Matplotlib-3.11.2-11557C)

Proyek Ujian Akhir Semester (UAS) mata kuliah **Statistik (PIF251314)** — *Pengujian Hipotesis dan Benchmarking Sistem Komputasi*, Semester 3 / TA 2026–2027, Program Studi Teknik Informatika, Fakultas Sains dan Teknologi, **UIN Sultan Syarif Kasim Riau**.

> **Judul Penelitian:** Komparasi Waktu Komputasi Operasi Vektor pada 1.000.000 Elemen Numerik antara For-Loop Native, List Comprehension, dan NumPy Vectorization di Python.  
> **Dosen Pengampu:** Siska Kurnia Gusti, S.T, M.Sc  
> **Kelas / Kelompok:** 3F / Kelompok 3

---

## Ringkasan Eksekutif

Pengujian dilakukan secara mandiri menggunakan data empiris terkontrol (`N = 1.000.000` elemen `float64`, `n = 30` pengulangan per metode, `warm-up = 5`, `seed = 42`, operasi `a * b + 1.5`).

- **Keputusan Statistik:** **Tolak H₀** (`Kruskal-Wallis H(2) = 64,6914`, `p = 8,96 × 10⁻¹⁵`, `ε² = 0,7206`). Terdapat perbedaan waktu komputasi yang signifikan di antara ketiga pendekatan.
- **Pendekatan Tercepat:** **NumPy Vectorization** dengan rata-rata **6,24 ms** — **15,86× lebih cepat** daripada For-Loop (**98,93 ms**, hemat **93,69%**) dan **14,69× lebih cepat** daripada List Comprehension (**91,66 ms**, hemat **93,19%**).
- **List Comprehension vs For-Loop:** Berbeda signifikan secara statistik (`p_MWU = 5,56 × 10⁻⁴`, `Cohen's d = 1,00`), namun peningkatan praktisnya relatif kecil (**1,08×**, hemat **7,27 ms** atau **7,35%** per eksekusi).

---

## Tim & Pembagian Peran

| No | Nama Lengkap | NIM | Peran | Tanggung Jawab Utama |
| :-: | :--- | :---: | :--- | :--- |
| 1 | **Muhammad Naji Mustafa Holik** | `12550112304` | Anggota 1 — System & Benchmarking Engineer | Menjalankan `01_benchmark.py`, mengontrol noise, mengumpulkan dataset mentah & spesifikasi lingkungan uji. |
| 2 | **Fatimah Azzahra** | `12550122331` | Anggota 2 — Data Management & Descriptive Analyst | Menjalankan `02_deskriptif_grafik.py`, validasi data & outlier, statistik deskriptif, serta visualisasi distribusi. |
| 3 | **Fauzan Pratama** | `12550112404` | Anggota 3 — Inferential Statistical Analyst | Menjalankan `03_uji_statistik.py`, uji asumsi, Kruskal-Wallis, post-hoc Bonferroni, effect size, dan interpretasi hasil. |

---

## Struktur Repositori

```text
UAS-STATISTIK-2026/
├── 01_benchmark.py                     # Skrip benchmarking mandiri (Anggota 1)
├── 02_deskriptif_grafik.py             # Skrip cek data, deskriptif & grafik (Anggota 2)
├── 03_uji_statistik.py                 # Skrip uji asumsi, Kruskal-Wallis & post-hoc (Anggota 3)
├── data_mentah_topik03.csv             # Data mentah hasil pengukuran (n = 30)
├── data_bersih_topik03.csv             # Data bersih siap analisis (n = 30)
├── spesifikasi_lingkungan_uji.txt      # Metadata otomatis perangkat & waktu uji
├── laporan_cek_data.txt                # Ringkasan duplikat, missing value & outlier
├── tabel_deskriptif.csv                # Ringkasan statistik deskriptif
├── tabel_uji_asumsi.csv                # Output uji normalitas & homogenitas varians
├── tabel_posthoc.csv                   # Output uji lanjut antar pasangan
├── hasil_uji_statistik.txt             # Log lengkap hasil uji statistik (rujukan utama)
├── grafik_boxplot.png                  # Boxplot distribusi waktu komputasi
├── grafik_line_run.png                 # Line plot urutan Run 1–30 + batas outlier
├── grafik_histogram_kurva_normal.png   # Histogram + kurva normal tiap metode
├── grafik_rata_ci95.png                # Perbandingan mean + 95% CI (skala log)
├── grafik_qqplot.png                   # Q-Q plot normalitas tiap metode
├── Laporan_UAS_Statistik_Topik03_Kelompok3_15Hal.docx
├── PPT_UAS_Statistik_Kelompok3_Revisi.pptx
└── README.md
```

---

## Desain Eksperimen & Lingkungan Uji

### Parameter Benchmarking

| Parameter | Nilai | Keterangan |
| :--- | :--- | :--- |
| Operasi vektor | `a * b + 1.5` | Perkalian elemen dan penjumlahan skalar |
| Ukuran input (`N`) | `1.000.000` elemen | Tipe `float64` per vektor |
| Pengulangan (`n`) | `30` kali per metode | Run 1 s.d. Run 30 |
| Fase *warm-up* | `5` kali per metode | Menstabilkan cache CPU & interpreter (tidak dicatat) |
| *Random seed* | `42` | `np.random.default_rng(42)` agar input identik |
| Kontrol memori & timer | `gc.collect()` + `time.perf_counter()` | Satuan milidetik (ms), 2 desimal |
| Waktu pengambilan data | 25 Desember 2026, 14.36 WIB | Dijalankan pada perangkat Anggota 1 |

### Spesifikasi Hardware & Software

| Komponen | Spesifikasi |
| :--- | :--- |
| Model CPU | `[Isi model CPU lengkap oleh Anggota 1]` |
| Kapasitas RAM | `[Isi kapasitas dan tipe RAM oleh Anggota 1]` |
| Penyimpanan | `[Isi jenis dan kapasitas SSD/HDD oleh Anggota 1]` |
| Sistem Operasi | Windows 11 (`10.0.26300`), Arsitektur `AMD64` |
| Jumlah Core Logis | 16 core logis |
| Versi Python | `3.13.7` |
| Pustaka Analisis | `pandas 3.1.2`, `NumPy 2.4.6`, `SciPy 1.18.1`, `Matplotlib 3.11.2` |

---

## Cara Menjalankan Ulang

1. **Instalasi pustaka** (pastikan Python 3.10+ sudah terpasang):
   ```bash
   pip install numpy pandas scipy matplotlib
   ```
2. **Jalankan skrip secara berurutan** (bisa lewat tombol **Run (`▶`)** di VS Code atau terminal):
   ```bash
   python 01_benchmark.py
   python 02_deskriptif_grafik.py
   python 03_uji_statistik.py
   ```
   - `01_benchmark.py` menghasilkan `data_mentah_topik03.csv` dan `spesifikasi_lingkungan_uji.txt`.
   - `02_deskriptif_grafik.py` menghasilkan `data_bersih_topik03.csv`, `tabel_deskriptif.csv`, `laporan_cek_data.txt`, dan 4 grafik EDA.
   - `03_uji_statistik.py` menghasilkan `hasil_uji_statistik.txt`, `tabel_uji_asumsi.csv`, `tabel_posthoc.csv`, dan `grafik_qqplot.png`.

---

## Ringkasan Hasil Analisis

### 1. Statistik Deskriptif (ms, `n = 30`)

| Ukuran Statistik | For-Loop | List Comprehension | NumPy |
| :--- | :---: | :---: | :---: |
| Mean | **98,93** | **91,66** | **6,24** |
| Median | 96,34 | 90,65 | 6,08 |
| Standar deviasi (SD) | 7,80 | 6,75 | 0,61 |
| Varians (ms²) | 60,82 | 45,54 | 0,37 |
| Minimum – Maksimum | 90,95 – 124,91 | 82,57 – 107,50 | 5,62 – 7,77 |
| Q1 / Q3 / IQR | 92,97 / 103,28 / 10,31 | 86,31 / 96,31 / 10,00 | 5,77 / 6,59 / 0,82 |
| Batas bawah / atas outlier | 77,51 / 118,74 | 71,30 / 111,32 | 4,54 / 7,83 |
| Jumlah outlier (`1,5 × IQR`) | 1 (Run 29: 124,91 ms) | 0 | 0 |
| Skewness | 1,56 | 0,62 | 1,19 |
| Koefisien variasi (%) | 7,88% | 7,36% | 9,71% |
| 95% CI | 96,02 – 101,84 | 89,14 – 94,18 | 6,01 – 6,47 |

*Catatan kualitas data:* 0 duplikat, 0 nilai kosong, 0 baris dihapus. Outlier Run 29 pada For-Loop dipertahankan karena mencerminkan variasi alami CPU.

### 2. Uji Asumsi (`α = 0,05`)

| Uji | Kelompok | Statistik | *p-value* | Kesimpulan |
| :--- | :--- | :---: | :---: | :---: |
| Shapiro-Wilk | For-Loop | `W = 0,8423` | `4,30 × 10⁻⁴` | Tidak normal |
| Shapiro-Wilk | List Comprehension | `W = 0,9372` | `0,0765` | Normal |
| Shapiro-Wilk | NumPy | `W = 0,8664` | `1,39 × 10⁻³` | Tidak normal |
| Levene (mean) | Ketiga kelompok | `F = 24,8234` | `2,95 × 10⁻⁹` | Tidak homogen |
| Brown-Forsythe (median) | Ketiga kelompok | `F = 17,2750` | `4,81 × 10⁻⁷` | Tidak homogen |

Karena asumsi normalitas dan homogenitas varians tidak terpenuhi, digunakan uji non-parametrik **Kruskal-Wallis** sebagai uji utama.

### 3. Uji Utama & Uji Lanjut (Bonferroni `α = 0,0167`)

- **Kruskal-Wallis:** `H(2) = 64,6914` (`χ² kritis = 5,9915`), `p = 8,96 × 10⁻¹⁵`, `ε² = 0,7206` → **Tolak H₀**.
- **Pembanding One-Way ANOVA:** `F(2, 87) = 2.240,5690`, `p = 1,48 × 10⁻⁷⁵` (kesimpulan searah).

| Pasangan | Selisih Mean (ms) | *p* (Mann-Whitney) | Hemat Waktu | *Speedup* | *Cohen's d* |
| :--- | :---: | :---: | :---: | :---: | :---: |
| List Comp vs For-Loop | −7,27 | `5,56 × 10⁻⁴` | 7,35% | **1,08×** | 1,00 |
| NumPy vs For-Loop | −92,69 | `3,01 × 10⁻¹¹` | 93,69% | **15,86×** | 16,76 |
| NumPy vs List Comp | −85,42 | `3,01 × 10⁻¹¹` | 93,19% | **14,69×** | 17,83 |

> Seluruh nilai inferensial merujuk langsung pada berkas `hasil_uji_statistik.txt` (untuk menghindari perubahan format notasi ilmiah oleh Excel lokal pada file CSV).

---

## Visualisasi

| Distribusi (Boxplot) | Histogram & Kurva Normal |
| :---: | :---: |
| ![Boxplot](grafik_boxplot.png) | ![Histogram](grafik_histogram_kurva_normal.png) |

| Perbandingan Mean & 95% CI | Normalitas (Q-Q Plot) |
| :---: | :---: |
| ![95% CI](grafik_rata_ci95.png) | ![Q-Q Plot](grafik_qqplot.png) |

---

## Keterbatasan Eksperimen

1. Pengujian hanya mencakup satu ukuran beban (`N = 1.000.000`) dan satu operasi (`a * b + 1.5`).
2. Pengukuran dilakukan pada satu perangkat uji; angka milidetik absolut dapat berbeda pada perangkat lain meski urutan efisiensinya tetap konsisten.
3. Satu outlier alami pada For-Loop (Run 29: `124,91 ms`) dipertahankan sehingga sedikit menggeser rata-rata dan *skewness* For-Loop.
