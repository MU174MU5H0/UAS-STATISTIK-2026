import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
INPUT_CSV = os.path.join(BASE_DIR, "data_mentah_topik03.csv")
CLEAN_CSV = os.path.join(BASE_DIR, "data_bersih_topik03.csv")
DESC_CSV = os.path.join(BASE_DIR, "tabel_deskriptif.csv")
CHECK_TXT = os.path.join(BASE_DIR, "laporan_cek_data.txt")

METHODS = [
    ("For_Loop_ms", "For-Loop", "#4E79A7"),
    ("List_Comprehension_ms", "List Comprehension", "#F28E2B"),
    ("NumPy_Vectorized_ms", "NumPy", "#59A14F"),
]

plt.rcParams["figure.facecolor"] = "white"
plt.rcParams["axes.facecolor"] = "white"


def load_csv_safely(path):
    df = pd.read_csv(path, sep=None, engine="python", encoding="utf-8-sig")
    df.columns = [str(c).strip().strip('"') for c in df.columns]
    if len(df.columns) == 1:
        raw_lines = []
        with open(path, "r", encoding="utf-8-sig") as f:
            for line in f:
                cleaned = line.strip().strip('"')
                if cleaned:
                    raw_lines.append([item.strip().strip('"') for item in cleaned.split(",")])
        df = pd.DataFrame(raw_lines[1:], columns=raw_lines[0])
    return df


def check_and_clean_data(df):
    raw_rows = len(df)
    dup_count = int(df.duplicated().sum())
    cols = [col for col, _, _ in METHODS]
    missing_before = {col: int(df[col].isna().sum()) for col in cols}
    df_clean = df.copy()
    df_clean["Run"] = pd.to_numeric(df_clean["Run"], errors="coerce")
    for col in cols:
        df_clean[col] = pd.to_numeric(df_clean[col], errors="coerce")
    df_clean = df_clean.drop_duplicates()
    df_clean = df_clean.dropna(subset=["Run"] + cols)
    df_clean["Run"] = df_clean["Run"].astype(int)
    for col in cols:
        df_clean = df_clean[df_clean[col] > 0]
    df_clean = df_clean.sort_values("Run").reset_index(drop=True)
    clean_rows = len(df_clean)

    lines = [
        "LAPORAN PEMERIKSAAN KUALITAS DATA",
        f"Jumlah baris awal      : {raw_rows}",
        f"Jumlah baris duplikat  : {dup_count}",
        f"Nilai kosong per kolom : {missing_before}",
        f"Jumlah baris bersih    : {clean_rows}",
        f"Baris dihapus          : {raw_rows - clean_rows}",
        "",
        "DETAIL OUTLIER (ATURAN 1,5 x IQR)",
    ]

    outlier_info = {}
    for col, label, _ in METHODS:
        s = df_clean[col]
        q1 = float(s.quantile(0.25))
        q3 = float(s.quantile(0.75))
        iqr = q3 - q1
        low = q1 - 1.5 * iqr
        high = q3 + 1.5 * iqr
        out_df = df_clean[(s < low) | (s > high)][["Run", col]]
        outlier_info[col] = {"low": low, "high": high, "count": len(out_df), "df": out_df}
        lines.append(f"{label}: batas bawah = {low:.2f} ms, batas atas = {high:.2f} ms, jumlah outlier = {len(out_df)}")
        if len(out_df) > 0:
            pairs = ", ".join(f"Run {int(r.Run)} ({float(getattr(r, col)):.2f} ms)" for r in out_df.itertuples())
            lines.append(f"  Daftar outlier: {pairs}")
        else:
            lines.append("  Daftar outlier: tidak ada")

    df_clean.to_csv(CLEAN_CSV, index=False)
    with open(CHECK_TXT, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    return df_clean, outlier_info


def compute_descriptive(df_clean, outlier_info):
    rows = []
    for col, label, _ in METHODS:
        s = df_clean[col]
        n = int(s.count())
        mean = float(s.mean())
        median = float(s.median())
        sd = float(s.std(ddof=1))
        var = float(s.var(ddof=1))
        vmin = float(s.min())
        q1 = float(s.quantile(0.25))
        q3 = float(s.quantile(0.75))
        vmax = float(s.max())
        iqr = q3 - q1
        skew = float(s.skew())
        cv = (sd / mean) * 100.0 if mean != 0 else 0.0
        sem = sd / np.sqrt(n)
        t_crit = float(stats.t.ppf(0.975, df=n - 1))
        ci_low = mean - t_crit * sem
        ci_high = mean + t_crit * sem
        rows.append({
            "Metode": label,
            "n": n,
            "Mean_ms": round(mean, 2),
            "Median_ms": round(median, 2),
            "SD_ms": round(sd, 2),
            "Varians_ms2": round(var, 2),
            "Minimum_ms": round(vmin, 2),
            "Q1_ms": round(q1, 2),
            "Q3_ms": round(q3, 2),
            "Maksimum_ms": round(vmax, 2),
            "IQR_ms": round(iqr, 2),
            "Skewness": round(skew, 2),
            "CV_persen": round(cv, 2),
            "Jumlah_Outlier": outlier_info[col]["count"],
            "CI95_Bawah_ms": round(ci_low, 2),
            "CI95_Atas_ms": round(ci_high, 2),
        })
    desc_df = pd.DataFrame(rows)
    desc_df.to_csv(DESC_CSV, index=False)
    return desc_df


def plot_boxplot(df_clean):
    rng = np.random.default_rng(0)
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.5))
    fig.suptitle("Distribusi Waktu Komputasi per Metode (N = 1.000.000, n = 30; sumbu-y berbeda)")
    for ax, (col, label, color) in zip(axes, METHODS):
        vals = df_clean[col].to_numpy()
        ax.boxplot(
            vals,
            patch_artist=True,
            boxprops={"facecolor": color, "alpha": 0.55},
            medianprops={"color": "black", "linewidth": 1.6},
        )
        jitter = rng.normal(1.0, 0.04, size=len(vals))
        ax.scatter(jitter, vals, color=color, edgecolor="black", linewidth=0.3, s=22, alpha=0.8)
        ax.set_title(f"{label}\nMean = {vals.mean():.2f} ms")
        ax.set_xticks([1])
        ax.set_xticklabels([label])
        ax.set_ylabel("Waktu komputasi (ms)")
        ax.grid(axis="y", linestyle="--", alpha=0.45)
    fig.tight_layout()
    fig.savefig(os.path.join(BASE_DIR, "grafik_boxplot.png"), dpi=200)
    plt.close(fig)


def plot_line_run(df_clean, outlier_info):
    fig, axes = plt.subplots(3, 1, figsize=(10.5, 7.8), sharex=True)
    fig.suptitle("Urutan Pengukuran Waktu Komputasi per Run (n = 30)")
    runs = df_clean["Run"].to_numpy()
    for ax, (col, label, color) in zip(axes, METHODS):
        vals = df_clean[col].to_numpy()
        low = outlier_info[col]["low"]
        high = outlier_info[col]["high"]
        ax.plot(runs, vals, marker="o", markersize=4.5, linewidth=1.6, color=color, label=label)
        ax.axhline(high, color="#E15759", linestyle=":", linewidth=1.3, label=f"Batas atas ({high:.2f} ms)")
        ax.axhline(low, color="#76B7B2", linestyle=":", linewidth=1.3, label=f"Batas bawah ({low:.2f} ms)")
        ax.set_ylabel("Waktu (ms)")
        ax.set_title(label, loc="left", fontsize=10.5)
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.legend(loc="upper right", fontsize=8.5, ncol=3)
    axes[-1].set_xlabel("Nomor Run")
    axes[-1].set_xticks(runs[::2] if len(runs) > 15 else runs)
    fig.tight_layout()
    fig.savefig(os.path.join(BASE_DIR, "grafik_line_run.png"), dpi=200)
    plt.close(fig)


def plot_histogram_bell(df_clean):
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.3))
    fig.suptitle("Histogram dan Kurva Normal Waktu Komputasi (n = 30)")
    for ax, (col, label, color) in zip(axes, METHODS):
        vals = df_clean[col].to_numpy()
        mean = vals.mean()
        median = np.median(vals)
        sd = vals.std(ddof=1)
        ax.hist(vals, bins=10, density=True, color=color, alpha=0.55, edgecolor="white")
        if sd > 0:
            x = np.linspace(vals.min() - 0.5 * sd, vals.max() + 0.5 * sd, 200)
            y = stats.norm.pdf(x, mean, sd)
            ax.plot(x, y, color=color, linewidth=2.0, label="Kurva normal")
        ax.axvline(mean, color="#E15759", linestyle="--", linewidth=1.4, label=f"Mean ({mean:.2f})")
        ax.axvline(median, color="black", linestyle=":", linewidth=1.4, label=f"Median ({median:.2f})")
        ax.set_title(label)
        ax.set_xlabel("Waktu komputasi (ms)")
        ax.set_ylabel("Densitas")
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(BASE_DIR, "grafik_histogram_kurva_normal.png"), dpi=200)
    plt.close(fig)


def plot_mean_ci(desc_df):
    labels = desc_df["Metode"].tolist()
    means = desc_df["Mean_ms"].to_numpy()
    err_low = means - desc_df["CI95_Bawah_ms"].to_numpy()
    err_high = desc_df["CI95_Atas_ms"].to_numpy() - means
    colors = [color for _, _, color in METHODS]

    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    bars = ax.bar(labels, means, color=colors, alpha=0.82, edgecolor="black", linewidth=0.6, width=0.55)
    ax.errorbar(
        labels,
        means,
        yerr=[err_low, err_high],
        fmt="none",
        ecolor="black",
        elinewidth=1.5,
        capsize=6,
    )
    ax.set_yscale("log")
    ax.set_ylabel("Rata-rata waktu komputasi (ms, skala log)")
    ax.set_title("Perbandingan Rata-rata Waktu Komputasi dengan 95% CI")
    ax.grid(axis="y", which="both", linestyle="--", alpha=0.35)
    for bar, mean, eh in zip(bars, means, err_high):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            (mean + eh) * 1.12,
            f"{mean:.2f} ms",
            ha="center",
            va="bottom",
            fontsize=9.5,
        )
    fig.tight_layout()
    fig.savefig(os.path.join(BASE_DIR, "grafik_rata_ci95.png"), dpi=200)
    plt.close(fig)


def main():
    if not os.path.exists(INPUT_CSV):
        raise FileNotFoundError(f"File tidak ditemukan: {INPUT_CSV}")
    df_raw = load_csv_safely(INPUT_CSV)
    df_clean, outlier_info = check_and_clean_data(df_raw)
    desc_df = compute_descriptive(df_clean, outlier_info)
    plot_boxplot(df_clean)
    plot_line_run(df_clean, outlier_info)
    plot_histogram_bell(df_clean)
    plot_mean_ci(desc_df)
    print("Selesai. File yang dihasilkan:")
    print("- data_bersih_topik03.csv")
    print("- tabel_deskriptif.csv")
    print("- laporan_cek_data.txt")
    print("- grafik_boxplot.png")
    print("- grafik_line_run.png")
    print("- grafik_histogram_kurva_normal.png")
    print("- grafik_rata_ci95.png")


if __name__ == "__main__":
    main()