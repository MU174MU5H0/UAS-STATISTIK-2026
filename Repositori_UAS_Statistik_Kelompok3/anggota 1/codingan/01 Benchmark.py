import csv
import gc
import os
import platform
import time
from datetime import datetime
import numpy as np

N = 1_000_000
REPEATS = 30
WARMUP = 5
SEED = 42
OUTPUT_CSV = "data_mentah_topik03.csv"
OUTPUT_INFO = "spesifikasi_lingkungan_uji.txt"


def run_for_loop(a_list, b_list):
    result = []
    for x, y in zip(a_list, b_list):
        result.append(x * y + 1.5)
    return result


def run_list_comprehension(a_list, b_list):
    return [x * y + 1.5 for x, y in zip(a_list, b_list)]


def run_numpy_vectorized(a_arr, b_arr):
    return a_arr * b_arr + 1.5


def measure_ms(func, arg1, arg2):
    gc.collect()
    start = time.perf_counter()
    _ = func(arg1, arg2)
    end = time.perf_counter()
    return (end - start) * 1000.0


def main():
    rng = np.random.default_rng(SEED)
    a_arr = rng.random(N, dtype=np.float64)
    b_arr = rng.random(N, dtype=np.float64)
    a_list = a_arr.tolist()
    b_list = b_arr.tolist()

    for _ in range(WARMUP):
        run_for_loop(a_list, b_list)
        run_list_comprehension(a_list, b_list)
        run_numpy_vectorized(a_arr, b_arr)

    rows = []
    for run in range(1, REPEATS + 1):
        t_loop = measure_ms(run_for_loop, a_list, b_list)
        t_comp = measure_ms(run_list_comprehension, a_list, b_list)
        t_numpy = measure_ms(run_numpy_vectorized, a_arr, b_arr)
        rows.append((run, round(t_loop, 2), round(t_comp, 2), round(t_numpy, 2)))

    with open(OUTPUT_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["Run", "For_Loop_ms", "List_Comprehension_ms", "NumPy_Vectorized_ms"])
        writer.writerows(rows)

    info_lines = [
        f"Waktu Pengambilan Data : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"Sistem Operasi         : {platform.system()} {platform.release()} ({platform.version()})",
        f"Arsitektur             : {platform.machine()}",
        f"Prosesor               : {platform.processor()}",
        f"Jumlah Core Logis      : {os.cpu_count()}",
        f"Versi Python           : {platform.python_version()}",
        f"Versi NumPy            : {np.__version__}",
        f"Ukuran Vektor (N)      : {N}",
        f"Jumlah Pengulangan (n) : {REPEATS}",
        f"Warm-up                : {WARMUP}",
        f"Random Seed            : {SEED}",
        "Operasi Vektor         : a * b + 1.5",
    ]

    with open(OUTPUT_INFO, "w", encoding="utf-8") as f:
        f.write("\n".join(info_lines) + "\n")

    print(f"Selesai. File tersimpan: {OUTPUT_CSV} dan {OUTPUT_INFO}")


if __name__ == "__main__":
    main()