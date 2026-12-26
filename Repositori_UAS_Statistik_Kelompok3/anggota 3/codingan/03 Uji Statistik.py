import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
INPUT_CSV = os.path.join(BASE_DIR, "data_bersih_topik03.csv")
OUT_TXT = os.path.join(BASE_DIR, "hasil_uji_statistik.txt")
OUT_ASUMSI = os.path.join(BASE_DIR, "tabel_uji_asumsi.csv")
OUT_POSTHOC = os.path.join(BASE_DIR, "tabel_posthoc.csv")
OUT_QQ = os.path.join(BASE_DIR, "grafik_qqplot.png")

ALPHA = 0.05
ALPHA_BONF = ALPHA / 3.0

METHODS = [
    ("For_Loop_ms", "For-Loop", "#4E79A7"),
    ("List_Comprehension_ms", "List Comprehension", "#F28E2B"),
    ("NumPy_Vectorized_ms", "NumPy", "#59A14F"),
]

PAIRS = [
    ("List_Comprehension_ms", "For_Loop_ms", "List Comprehension vs For-Loop"),
    ("NumPy_Vectorized_ms", "For_Loop_ms", "NumPy vs For-Loop"),
    ("NumPy_Vectorized_ms", "List_Comprehension_ms", "NumPy vs List Comprehension"),
]

plt.rcParams["figure.facecolor"] = "white"
plt.rcParams["axes.facecolor"] = "white"


def welch_stats(x, y):
    nx, ny = len(x), len(y)
    mx, my = float(np.mean(x)), float(np.mean(y))
    vx, vy = float(np.var(x, ddof=1)), float(np.var(y, ddof=1))
    diff = mx - my
    se = np.sqrt(vx / nx + vy / ny)
    num = (vx / nx + vy / ny) ** 2
    den = ((vx / nx) ** 2) / (nx - 1) + ((vy / ny) ** 2) / (ny - 1)
    df = float(num / den) if den > 0 else float(nx + ny - 2)
    t_stat = float(diff / se) if se > 0 else 0.0
    p_val = float(2.0 * stats.t.sf(abs(t_stat), df))
    t_crit = float(stats.t.ppf(0.975, df))
    ci_low = diff - t_crit * se
    ci_high = diff + t_crit * se
    return diff, ci_low, ci_high, t_stat, df, p_val


def cohens_d(x, y):
    nx, ny = len(x), len(y)
    vx, vy = float(np.var(x, ddof=1)), float(np.var(y, ddof=1))
    pooled_var = ((nx - 1) * vx + (ny - 1) * vy) / (nx + ny - 2)
    pooled_sd = np.sqrt(pooled_var)
    if pooled_sd == 0:
        return 0.0
    return float(abs(np.mean(x) - np.mean(y)) / pooled_sd)


def plot_qq(df):
    fig, axes = plt.subplots(1, 3, figsize=(12.2, 4.0))
    fig.suptitle("Q-Q Plot Normalitas Waktu Komputasi per Metode")
    for ax, (col, label, color) in zip(axes, METHODS):
        vals = df[col].to_numpy()
        w_stat, p_val = stats.shapiro(vals)
        stats.probplot(vals, dist="norm", plot=ax)
        ax.get_lines()[0].set_color(color)
        ax.get_lines()[0].set_markersize(4.5)
        ax.get_lines()[1].set_color("#E15759")
        ax.get_lines()[1].set_linewidth(1.5)
        ax.set_title(f"{label}\nShapiro W = {w_stat:.4f}, p = {p_val:.4g}")
        ax.set_xlabel("Kuantil teoretis normal")
        ax.set_ylabel("Nilai terurut (ms)")
        ax.grid(True, linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(OUT_QQ, dpi=200)
    plt.close(fig)


def main():
    if not os.path.exists(INPUT_CSV):
        raise FileNotFoundError(f"File tidak ditemukan: {INPUT_CSV}")

    df = pd.read_csv(INPUT_CSV)
    groups = [df[col].to_numpy(dtype=float) for col, _, _ in METHODS]
    labels = [label for _, label, _ in METHODS]

    asumsi_rows = []
    normal_flags = []
    for (col, label, _), arr in zip(METHODS, groups):
        w_stat, p_val = stats.shapiro(arr)
        is_normal = p_val >= ALPHA
        normal_flags.append(is_normal)
        asumsi_rows.append({
            "Uji": "Shapiro-Wilk",
            "Kelompok": label,
            "Statistik": round(float(w_stat), 4),
            "p_value": float(p_val),
            "Kesimpulan": "Normal" if is_normal else "Tidak normal",
        })

    lev_mean_f, lev_mean_p = stats.levene(*groups, center="mean")
    lev_med_f, lev_med_p = stats.levene(*groups, center="median")
    homogen = lev_mean_p >= ALPHA
    asumsi_rows.append({
        "Uji": "Levene (pusat = mean)",
        "Kelompok": "Ketiga kelompok",
        "Statistik": round(float(lev_mean_f), 4),
        "p_value": float(lev_mean_p),
        "Kesimpulan": "Homogen" if homogen else "Tidak homogen",
    })
    asumsi_rows.append({
        "Uji": "Brown-Forsythe (pusat = median)",
        "Kelompok": "Ketiga kelompok",
        "Statistik": round(float(lev_med_f), 4),
        "p_value": float(lev_med_p),
        "Kesimpulan": "Homogen" if lev_med_p >= ALPHA else "Tidak homogen",
    })

    asumsi_df = pd.DataFrame(asumsi_rows)
    asumsi_df.to_csv(OUT_ASUMSI, index=False)

    plot_qq(df)

    all_normal = all(normal_flags)
    use_parametric = all_normal and homogen

    f_stat, anova_p = stats.f_oneway(*groups)
    h_stat, kw_p = stats.kruskal(*groups)
    k = len(groups)
    n_total = sum(len(g) for g in groups)
    df_kw = k - 1
    chi2_crit = float(stats.chi2.ppf(1.0 - ALPHA, df=df_kw))
    eps_sq = float((h_stat - k + 1) / (n_total - k)) if n_total > k else 0.0
    df_between = k - 1
    df_within = n_total - k
    f_crit = float(stats.f.ppf(1.0 - ALPHA, df_between, df_within))

    ranks = stats.rankdata(np.concatenate(groups))
    idx = 0
    mean_ranks = []
    for label, g in zip(labels, groups):
        mean_ranks.append(f"{label}: {ranks[idx:idx + len(g)].mean():.2f}")
        idx += len(g)

    lines = [
        "HASIL UJI ASUMSI, UJI HIPOTESIS, DAN UKURAN EFEK",
        f"Taraf signifikansi (alpha)   : {ALPHA}",
        f"Alpha Bonferroni (3 pasang)  : {ALPHA_BONF:.4f}",
        "",
        "1. UJI ASUMSI",
    ]
    for row in asumsi_rows:
        lines.append(
            f"- {row['Uji']} ({row['Kelompok']}): statistik = {row['Statistik']}, "
            f"p = {row['p_value']:.4e} -> {row['Kesimpulan']}"
        )

    lines.append("")
    if use_parametric:
        decision = "Tolak H0" if anova_p < ALPHA else "Gagal Tolak H0"
        lines.extend([
            "2. UJI UTAMA TERPILIH: ONE-WAY ANOVA (asumsi normalitas & homogenitas terpenuhi)",
            f"- F({df_between}, {df_within}) = {f_stat:.4f}",
            f"- Nilai kritis F = {f_crit:.4f}",
            f"- p-value = {anova_p:.4e}",
            f"- Keputusan = {decision}",
            f"- Pembanding Kruskal-Wallis: H({df_kw}) = {h_stat:.4f}, p = {kw_p:.4e}, epsilon^2 = {eps_sq:.4f}",
        ])
    else:
        decision = "Tolak H0" if kw_p < ALPHA else "Gagal Tolak H0"
        lines.extend([
            "2. UJI UTAMA TERPILIH: KRUSKAL-WALLIS (asumsi normalitas/homogenitas tidak terpenuhi)",
            f"- H({df_kw}) = {h_stat:.4f}",
            f"- Nilai kritis chi-square = {chi2_crit:.4f}",
            f"- p-value = {kw_p:.4e}",
            f"- Ukuran efek epsilon^2 = {eps_sq:.4f}",
            f"- Rata-rata peringkat = {'; '.join(mean_ranks)}",
            f"- Keputusan = {decision}",
            f"- Pembanding One-Way ANOVA: F({df_between}, {df_within}) = {f_stat:.4f}, nilai kritis F = {f_crit:.4f}, p = {anova_p:.4e}",
        ])

    tukey_res = stats.tukey_hsd(*groups)
    pair_map = {
        "List Comprehension vs For-Loop": (1, 0),
        "NumPy vs For-Loop": (2, 0),
        "NumPy vs List Comprehension": (2, 1),
    }

    posthoc_rows = []
    lines.append("")
    lines.append("3. UJI LANJUT (POST-HOC) DAN DAMPAK PRAKTIS")
    for fast_col, slow_col, pair_name in PAIRS:
        fast = df[fast_col].to_numpy(dtype=float)
        slow = df[slow_col].to_numpy(dtype=float)
        diff, ci_low, ci_high, t_stat, df_w, p_welch = welch_stats(fast, slow)
        u_stat, p_mwu = stats.mannwhitneyu(fast, slow, alternative="two-sided")
        i_fast, i_slow = pair_map[pair_name]
        p_tukey = float(tukey_res.pvalue[i_fast, i_slow])
        d_val = cohens_d(fast, slow)
        mean_fast = float(np.mean(fast))
        mean_slow = float(np.mean(slow))
        saved_pct = ((mean_slow - mean_fast) / mean_slow) * 100.0 if mean_slow > 0 else 0.0
        speedup = mean_slow / mean_fast if mean_fast > 0 else 0.0
        sig_utama = (p_tukey < ALPHA) if use_parametric else (p_mwu < ALPHA_BONF)

        posthoc_rows.append({
            "Pasangan": pair_name,
            "Selisih_Mean_ms": round(diff, 2),
            "CI95_Bawah_ms": round(ci_low, 2),
            "CI95_Atas_ms": round(ci_high, 2),
            "MannWhitney_U": round(float(u_stat), 2),
            "p_MannWhitney": float(p_mwu),
            "p_TukeyHSD": float(p_tukey),
            "Welch_t": round(t_stat, 4),
            "Welch_df": round(df_w, 2),
            "p_Welch": float(p_welch),
            "Hemat_Waktu_persen": round(saved_pct, 2),
            "Speedup_x": round(speedup, 2),
            "Cohens_d": round(d_val, 2),
            "Signifikan_Uji_Utama": "Ya" if sig_utama else "Tidak",
        })

        lines.extend([
            f"- {pair_name}",
            f"  Selisih rata-rata = {diff:.2f} ms (95% CI: {ci_low:.2f} s.d. {ci_high:.2f} ms)",
            f"  Mann-Whitney U = {u_stat:.2f}, p = {p_mwu:.4e} (batas Bonferroni {ALPHA_BONF:.4f})",
            f"  Tukey HSD p = {p_tukey:.4e}",
            f"  Welch t({df_w:.2f}) = {t_stat:.4f}, p = {p_welch:.4e}",
            f"  Hemat waktu = {saved_pct:.2f}%, Speedup = {speedup:.2f}x, Cohen's d = {d_val:.2f}",
            f"  Signifikan (uji utama) = {'Ya' if sig_utama else 'Tidak'}",
        ])

    posthoc_df = pd.DataFrame(posthoc_rows)
    posthoc_df.to_csv(OUT_POSTHOC, index=False)

    with open(OUT_TXT, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    print("Selesai. File yang dihasilkan:")
    print("- hasil_uji_statistik.txt")
    print("- tabel_uji_asumsi.csv")
    print("- tabel_posthoc.csv")
    print("- grafik_qqplot.png")


if __name__ == "__main__":
    main()