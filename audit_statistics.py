#!/usr/bin/env python3
"""
Auditoria estatística completa dos resultados do conjunto de teste cego (N = 300)
para os experimentos E1 a E4 (Real-ESRGAN 2x vs. Interpolação Bicúbica).

Reproduz integralmente:
  - Estatísticas descritivas: média, desvio-padrão (DP), mediana e intervalo interquartil (IIQ)
  - Tabela 3: Desempenho global vs. interpolação bicúbica (Família 1, Holm-Bonferroni, m=12)
  - Tabela 4: Transições entre configurações experimentais (Família 2, Holm-Bonferroni, m=12)
  - Tabela 5: Estratificação de E4 por tercis de nitidez espacial (variância Laplaciana)
  - Verificações complementares: Shapiro-Wilk, teste exato dos sinais, permutação pareada
    (20.000 réplicas), Holm-Bonferroni conjunto (m=24) e correlações de Pearson/Spearman.

Uso:
    python audit_statistics.py --data-dir .
"""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

SEED = 42
N_BOOT = 10_000
N_PERM = 20_000

FILES = {
    "E1": "test_metrics_E1_500imgs_light.csv",
    "E2": "test_metrics_E2_500imgs_severe.csv",
    "E3": "test_metrics_E3_1500imgs_severe.csv",
    "E4": "test_metrics_E4_2843imgs_severe.csv",
}

METRICS = [
    ("psnr", "PSNR (dB)", True),   # maior = melhor
    ("ssim", "SSIM", True),        # maior = melhor
    ("lpips", "LPIPS", False),     # menor = melhor
]


def load_datasets(data_dir: Path) -> dict[str, pd.DataFrame]:
    dfs = {}
    ref_files = None
    for exp, fname in FILES.items():
        path = data_dir / fname
        if not path.exists():
            raise FileNotFoundError(f"Arquivo não encontrado: {path}")
        df = pd.read_csv(path).sort_values("filename").reset_index(drop=True)
        if ref_files is None:
            ref_files = df["filename"].tolist()
        elif df["filename"].tolist() != ref_files:
            raise ValueError(f"Desalinhamento de amostras em {exp}!")
        dfs[exp] = df
    return dfs


def iqr(arr: np.ndarray) -> float:
    q1, q3 = np.percentile(arr, [25, 75])
    return float(q3 - q1)


def bootstrap_ci(diff: np.ndarray, stat_fn=np.mean, n_boot: int = N_BOOT, seed: int = SEED) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    n = len(diff)
    idx = rng.integers(0, n, size=(n_boot, n))
    samples = stat_fn(diff[idx], axis=1)
    lo, hi = np.percentile(samples, [2.5, 97.5])
    return float(lo), float(hi)


def paired_permutation_test(diff: np.ndarray, n_perm: int = N_PERM, seed: int = SEED) -> float:
    rng = np.random.default_rng(seed)
    obs = abs(np.mean(diff))
    signs = rng.choice([-1.0, 1.0], size=(n_perm, len(diff)))
    perm_means = np.abs(np.mean(signs * diff[None, :], axis=1))
    return float((np.sum(perm_means >= obs) + 1) / (n_perm + 1))


def rank_biserial_paired(diff: np.ndarray) -> float:
    nz = diff[diff != 0]
    ranks = stats.rankdata(np.abs(nz))
    w_pos = float(np.sum(ranks[nz > 0]))
    w_neg = float(np.sum(ranks[nz < 0]))
    return (w_pos - w_neg) / (w_pos + w_neg)


def holm_bonferroni(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m, dtype=float)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, (m - rank) * pvals[idx])
        running_max = max(running_max, val)
        adj[idx] = running_max
    return adj.tolist()


def psnr_to_mse(psnr_vals: np.ndarray) -> np.ndarray:
    return (255.0 ** 2) / (10.0 ** (psnr_vals / 10.0))


def paired_summary(a: np.ndarray, b: np.ndarray, higher_is_better: bool, is_psnr: bool = False) -> dict:
    """Compara b (destino/modelo) contra a (origem/baseline): diff = b - a."""
    diff = b - a
    ci_mean = bootstrap_ci(diff, np.mean)
    ci_med = bootstrap_ci(diff, np.median)
    shapiro_p = float(stats.shapiro(diff).pvalue)
    wilc = stats.wilcoxon(diff, zero_method="wilcox", alternative="two-sided")
    n_zeros = int(np.sum(diff == 0))
    n_wins = int(np.sum(diff > 0) if higher_is_better else np.sum(diff < 0))
    n_pos = int(np.sum(diff > 0))
    sign_p = float(stats.binomtest(n_pos, len(diff) - n_zeros, p=0.5, alternative="two-sided").pvalue)
    perm_p = paired_permutation_test(diff)
    r_rb = rank_biserial_paired(diff)
    skew = float(stats.skew(diff, bias=False))

    out = {
        "mean_a": float(np.mean(a)),
        "sd_a": float(np.std(a, ddof=1)),
        "med_a": float(np.median(a)),
        "iiq_a": iqr(a),
        "mean_b": float(np.mean(b)),
        "sd_b": float(np.std(b, ddof=1)),
        "med_b": float(np.median(b)),
        "iiq_b": iqr(b),
        "delta_mean": float(np.mean(diff)),
        "ci_mean_lo": ci_mean[0],
        "ci_mean_hi": ci_mean[1],
        "delta_med": float(np.median(diff)),
        "ci_med_lo": ci_med[0],
        "ci_med_hi": ci_med[1],
        "iiq_diff": iqr(diff),
        "wins": n_wins,
        "win_pct": 100.0 * n_wins / len(diff),
        "r_rb": r_rb,
        "skew": skew,
        "shapiro_p": shapiro_p,
        "wilcoxon_p": float(wilc.pvalue),
        "sign_p": sign_p,
        "perm_p": perm_p,
        "n_zeros": n_zeros,
    }
    if is_psnr:
        out["mse_ratio"] = float(np.mean(psnr_to_mse(b)) / np.mean(psnr_to_mse(a)))
        out["rel_pct"] = np.nan
    else:
        out["mse_ratio"] = np.nan
        out["rel_pct"] = 100.0 * float(np.mean(diff) / np.mean(a))
    return out


def fisher_r_ci(x: np.ndarray, y: np.ndarray) -> tuple[float, float, float, float]:
    r, p = stats.pearsonr(x, y)
    z = np.arctanh(r)
    se = 1.0 / np.sqrt(len(x) - 3)
    lo, hi = np.tanh([z - 1.959963984540054 * se, z + 1.959963984540054 * se])
    return float(r), float(lo), float(hi), float(p)


def spearman_boot_ci(x: np.ndarray, y: np.ndarray, n_boot: int = N_BOOT, seed: int = SEED) -> tuple[float, float, float, float]:
    rho, p = stats.spearmanr(x, y)
    rng = np.random.default_rng(seed)
    n = len(x)
    rhos = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        rhos[i] = stats.spearmanr(x[idx], y[idx]).statistic
    lo, hi = np.percentile(rhos, [2.5, 97.5])
    return float(rho), float(lo), float(hi), float(p)


def run_audit(data_dir: Path) -> None:
    dfs = load_datasets(data_dir)
    n = len(dfs["E1"])
    print(f"=== AUDITORIA ESTATÍSTICA — TESTE CEGO (N = {n}) ===\n")

    # Família 1: Real-ESRGAN vs. Bicúbica (Tabela 3)
    fam1_rows = []
    for exp in ["E1", "E2", "E3", "E4"]:
        df = dfs[exp]
        for key, label, hib in METRICS:
            res = paired_summary(
                df[f"bicubic_{key}"].to_numpy(),
                df[f"realesrgan_{key}"].to_numpy(),
                higher_is_better=hib,
                is_psnr=(key == "psnr"),
            )
            res["exp"] = exp
            res["metric"] = label
            fam1_rows.append(res)

    fam1 = pd.DataFrame(fam1_rows)
    fam1["p_holm"] = holm_bonferroni(fam1["wilcoxon_p"].tolist())

    # Família 2: Transições entre experimentos (Tabela 4)
    transitions = [("E1", "E2"), ("E2", "E3"), ("E3", "E4"), ("E2", "E4")]
    fam2_rows = []
    for src, dst in transitions:
        for key, label, hib in METRICS:
            res = paired_summary(
                dfs[src][f"realesrgan_{key}"].to_numpy(),
                dfs[dst][f"realesrgan_{key}"].to_numpy(),
                higher_is_better=hib,
                is_psnr=(key == "psnr"),
            )
            res["transition"] = f"{src}->{dst}"
            res["metric"] = label
            fam2_rows.append(res)

    fam2 = pd.DataFrame(fam2_rows)
    fam2["p_holm"] = holm_bonferroni(fam2["wilcoxon_p"].tolist())

    # Verificação conjunta (m = 24)
    all_p = fam1["wilcoxon_p"].tolist() + fam2["wilcoxon_p"].tolist()
    all_adj = holm_bonferroni(all_p)
    fam1["p_holm_24"] = all_adj[:12]
    fam2["p_holm_24"] = all_adj[12:]

    print("--- ESTATÍSTICAS DESCRITIVAS: Bicúbica (a) vs. Real-ESRGAN (b) ---")
    cols_desc = ["exp", "metric", "mean_a", "sd_a", "med_a", "iiq_a", "mean_b", "sd_b", "med_b", "iiq_b"]
    print(fam1[cols_desc].to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    print("\n--- TABELA 3: Inferência Real-ESRGAN vs. Bicúbica (Família 1, m=12) ---")
    cols1 = ["exp", "metric", "delta_mean", "ci_mean_lo", "ci_mean_hi",
             "delta_med", "ci_med_lo", "ci_med_hi", "iiq_diff",
             "wins", "r_rb", "wilcoxon_p", "p_holm", "sign_p", "perm_p", "mse_ratio"]
    print(fam1[cols1].to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    print("\n--- TABELA 4: Transições entre Experimentos (Família 2, m=12) ---")
    cols2 = ["transition", "metric", "delta_mean", "ci_mean_lo", "ci_mean_hi",
             "delta_med", "ci_med_lo", "ci_med_hi", "iiq_diff",
             "wins", "r_rb", "p_holm", "sign_p", "perm_p", "mse_ratio", "rel_pct"]
    print(fam2[cols2].to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    # Checagens de normalidade e decisão m=12 vs m=24
    print("\n--- DIAGNÓSTICOS DE PRESSUPOSTOS ---")
    print(f"Shapiro-Wilk p < 0,05 — Família 1: {(fam1['shapiro_p'] < 0.05).sum()}/12 | Família 2: {(fam2['shapiro_p'] < 0.05).sum()}/12")
    print(f"Diferenças exatamente nulas nos 24 testes: {int(fam1['n_zeros'].sum() + fam2['n_zeros'].sum())}")
    same_decisions = ((fam1["p_holm"] < 0.05) == (fam1["p_holm_24"] < 0.05)).all() and \
                     ((fam2["p_holm"] < 0.05) == (fam2["p_holm_24"] < 0.05)).all()
    print(f"Decisões idênticas sob Holm conjunto (m=24): {same_decisions}")

    # Tabela 5: Estratificação de E4 por tercis de nitidez espacial
    print("\n--- TABELA 5: Estratificação de E4 por Tercis de Nitidez Espacial ---")
    df4 = dfs["E4"].copy()
    df4["tercil"] = pd.qcut(df4["gt_sharpness"], q=3, labels=["T1 (Baixa)", "T2 (Média)", "T3 (Alta)"])
    for t, g in df4.groupby("tercil", observed=True):
        s_min, s_max = g["gt_sharpness"].min(), g["gt_sharpness"].max()
        print(
            f"{t:10s} [{s_min:6.1f} a {s_max:6.1f}; n={len(g)}] | "
            f"PSNR Bic={g['bicubic_psnr'].mean():.2f}, E4={g['realesrgan_psnr'].mean():.2f} | "
            f"SSIM Bic={g['bicubic_ssim'].mean():.4f}, E4={g['realesrgan_ssim'].mean():.4f} | "
            f"LPIPS Bic={g['bicubic_lpips'].mean():.4f}, E4={g['realesrgan_lpips'].mean():.4f} "
            f"(Δ={(g['realesrgan_lpips'] - g['bicubic_lpips']).mean():+.4f})"
        )

    # Correlações em E4
    print("\n--- CORRELAÇÕES COM ATRIBUTOS DA REFERÊNCIA (E4) ---")
    r_lp, lo, hi, p = fisher_r_ci(df4["gt_sharpness"].to_numpy(), df4["realesrgan_lpips"].to_numpy())
    rho_lp, rlo, rhi, rp = spearman_boot_ci(df4["gt_sharpness"].to_numpy(), df4["realesrgan_lpips"].to_numpy())
    print(f"Nitidez vs. LPIPS (E4):    Pearson r={r_lp:.3f} [{lo:.3f}; {hi:.3f}] (p={p:.2e}) | Spearman ρ={rho_lp:.3f} [{rlo:.3f}; {rhi:.3f}] (p={rp:.2e})")
    r_bic, blo, bhi, bp = fisher_r_ci(df4["gt_sharpness"].to_numpy(), df4["bicubic_lpips"].to_numpy())
    print(f"Nitidez vs. LPIPS (Bic.):  Pearson r={r_bic:.3f} [{blo:.3f}; {bhi:.3f}] (p={bp:.2e})")
    r_ps, plo, phi, pp = fisher_r_ci(df4["gt_sharpness"].to_numpy(), df4["realesrgan_psnr"].to_numpy())
    print(f"Nitidez vs. PSNR (E4):     Pearson r={r_ps:.3f} [{plo:.3f}; {phi:.3f}] (p={pp:.2e})")
    r_lum, llo, lhi, lp = fisher_r_ci(df4["gt_brightness"].to_numpy(), df4["realesrgan_lpips"].to_numpy())
    print(f"Luminância vs. LPIPS (E4): Pearson r={r_lum:.3f} [{llo:.3f}; {lhi:.3f}] (p={lp:.3f})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Auditoria estatística dos resultados do TCC.")
    parser.add_argument("--data-dir", type=Path, default=Path("."), help="Diretório contendo os arquivos test_metrics_*.csv")
    args = parser.parse_args()
    run_audit(args.data_dir)
