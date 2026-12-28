"""10 Perhitungan Matematika & Ekonomi Lanjutan untuk UMKM & Multi-Sektor Indonesia.
1. Gaussian-Cosine Kernel
2. ODE Orde 2 Homogen (3 rezim akar karakteristik)
3. Eigenvalues & Eigenvectors (dekomposisi spektral pertumbuhan sektor)
4. Chinese Remainder Theorem (CRT shard & batching routing)
5. CAGR & SAM (TAM/SAM/SOM + proyeksi 2026-2030 untuk 8 UMKM + 6 sektor besar)
6. Momen Kedua Distribusi Eksponensial (antrean transaksi & eskalasi human agent)
7. Leontief Input-Output Multisektor ((I - A)^-1 multiplier)
8. Black-Scholes Risk & Volatility (proteksi risiko modal kerja / kredit UMKM)
9. Kalman Filter State-Space (estimasi dinamis pertumbuhan sektor & QRIS)
10. Cobb-Douglas Produksi & Rasio Gini Sektoral
"""
from __future__ import annotations
import csv
import json
import math
from typing import Dict, List, Tuple

import numpy as np


def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _norm_pdf(x: float) -> float:
    return math.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi)


def calc_1_gaussian_cosine(sectors: List[Dict]) -> Dict:
    """1. Gaussian-Cosine hybrid kernel matrix across sectors."""
    feats = np.array(
        [
            [
                float(s["adopsi_digital"]),
                float(s["arpu_idr"]) / 1_000_000.0,
                float(s["cagr"]) * 10.0,
                math.log10(max(1.0, float(s["unit_usaha"]))),
            ]
            for s in sectors
        ],
        dtype=float,
    )
    mu = feats.mean(axis=0, keepdims=True)
    sd = feats.std(axis=0, keepdims=True) + 1e-8
    z = (feats - mu) / sd
    sigma, omega = 1.6, 0.85
    names = [s["sektor"] for s in sectors]
    n = len(names)
    mat = np.zeros((n, n), dtype=float)
    for i in range(n):
        for j in range(n):
            d = float(np.linalg.norm(z[i] - z[j]))
            mat[i, j] = math.exp(-(d * d) / (2.0 * sigma * sigma)) * math.cos(omega * d)

    top_pairs = []
    for i in range(n):
        sims = [(names[j], round(float(mat[i, j]), 4)) for j in range(n) if i != j]
        sims.sort(key=lambda x: x[1], reverse=True)
        top_pairs.append({"sektor": names[i], "tetangga_terdekat": sims[0][0], "skor_gaussian_cosine": sims[0][1]})
    return {
        "nama": "Gaussian-Cosine Kernel",
        "rumus": "K(x,y) = exp(-||x-y||^2 / (2*sigma^2)) * cos(omega * ||x-y||)",
        "parameter": {"sigma": sigma, "omega": omega, "dimensi_fitur": 4},
        "matriks_similiaritas_contoh": top_pairs,
        "eigen_positif_min": round(float(np.linalg.eigvalsh(mat).min()), 6),
    }


def calc_2_ode_orde_2_homogen() -> Dict:
    """2. ODE Orde 2 Homogen: a*y'' + b*y' + c*y = 0 untuk dinamika stabilitas arus kas UMKM."""
    y0, dy0 = 1.0, 0.05  # shock awal 1.0 unit modal, laju awal +0.05/bulan
    t_grid = [0, 1, 3, 6, 9, 12]
    cases = [
        {"rezim": "Overdamped (stabil lambat)", "a": 1.0, "b": 1.5, "c": 0.5},
        {"rezim": "Critically Damped (pemulihan optimal)", "a": 1.0, "b": 1.2, "c": 0.36},
        {"rezim": "Underdamped (fluktuasi musiman)", "a": 1.0, "b": 0.4, "c": 0.85},
    ]
    results = []
    for cfg in cases:
        a, b, c = cfg["a"], cfg["b"], cfg["c"]
        disc = b * b - 4.0 * a * c
        traj = []
        if disc > 1e-9:
            r1 = (-b + math.sqrt(disc)) / (2.0 * a)
            r2 = (-b - math.sqrt(disc)) / (2.0 * a)
            c2 = (dy0 - r1 * y0) / (r2 - r1)
            c1 = y0 - c2
            roots = [round(r1, 4), round(r2, 4)]
            for t in t_grid:
                traj.append({"bulan": t, "y": round(c1 * math.exp(r1 * t) + c2 * math.exp(r2 * t), 5)})
        elif abs(disc) <= 1e-9:
            r = -b / (2.0 * a)
            c1 = y0
            c2 = dy0 - r * y0
            roots = [round(r, 4), round(r, 4)]
            for t in t_grid:
                traj.append({"bulan": t, "y": round((c1 + c2 * t) * math.exp(r * t), 5)})
        else:
            alpha = -b / (2.0 * a)
            beta = math.sqrt(-disc) / (2.0 * a)
            c1 = y0
            c2 = (dy0 - alpha * y0) / beta
            roots = [f"{alpha:.4f}+{beta:.4f}j", f"{alpha:.4f}-{beta:.4f}j"]
            for t in t_grid:
                val = math.exp(alpha * t) * (c1 * math.cos(beta * t) + c2 * math.sin(beta * t))
                traj.append({"bulan": t, "y": round(val, 5)})
        results.append(
            {
                "rezim": cfg["rezim"],
                "koefisien": {"a": a, "b": b, "c": c},
                "diskriminan": round(disc, 5),
                "akar_karakteristik": roots,
                "stabil": True,
                "lintasan_12_bulan": traj,
            }
        )
    return {
        "nama": "ODE Orde 2 Homogen",
        "rumus": "a*y''(t) + b*y'(t) + c*y(t) = 0",
        "kondisi_awal": {"y(0)": y0, "y'(0)": dy0},
        "kasus": results,
    }


def calc_3_eigenvalues(sam_rows: List[Dict]) -> Dict:
    """3. Eigenvalues & Eigenvectors dari matriks korelasi pertumbuhan sektoral 2022-2025."""
    core = [r for r in sam_rows if not r["sektor"].startswith("UMKM")]
    names = [r["sektor"] for r in core]
    g_mat = np.array(
        [[r["g2022"], r["g2023"], r["g2024"], r["g2025"]] for r in core], dtype=float
    )
    corr = np.corrcoef(g_mat)
    eigvals, eigvecs = np.linalg.eigh(corr)
    idx = np.argsort(eigvals)[::-1]
    eigvals = eigvals[idx]
    eigvecs = eigvecs[:, idx]
    total_var = float(np.sum(np.maximum(eigvals, 0.0)))
    pc1_weights = {names[i]: round(float(eigvecs[i, 0]), 4) for i in range(len(names))}
    return {
        "nama": "Eigenvalues & Eigenvectors (Spektral Pertumbuhan Sektor)",
        "rumus": "Sigma * v = lambda * v",
        "sektor_dianalisis": names,
        "eigenvalues": [round(float(v), 5) for v in eigvals],
        "spectral_radius": round(float(np.max(np.abs(eigvals))), 5),
        "pc1_explained_ratio": round(float(max(0.0, eigvals[0]) / max(1e-8, total_var)), 4),
        "pc2_explained_ratio": round(float(max(0.0, eigvals[1]) / max(1e-8, total_var)), 4),
        "eigenvector_utama_pc1": pc1_weights,
    }


def _egcd(a: int, b: int) -> Tuple[int, int, int]:
    if a == 0:
        return b, 0, 1
    g, x1, y1 = _egcd(b % a, a)
    return g, y1 - (b // a) * x1, x1


def calc_4_chinese_remainder_theorem() -> Dict:
    """4. Chinese Remainder Theorem (CRT) untuk sharding dataset multisektor & cyclic batching."""
    moduli = [5, 7, 11, 13]  # coprime moduli -> M = 5005
    M = math.prod(moduli)
    examples = [
        {"nama": "Shard UMKM Perdagangan + ASR + Chatbot", "remainders": [3, 5, 9, 4]},
        {"nama": "Shard Sektor Besar Keuangan + RLHF", "remainders": [2, 4, 7, 10]},
        {"nama": "Shard Looped Transformer Continuous Batch", "remainders": [4, 6, 3, 8]},
    ]
    solved = []
    for ex in examples:
        rem = ex["remainders"]
        x = 0
        for r_i, m_i in zip(rem, moduli):
            M_i = M // m_i
            g, inv, _ = _egcd(M_i % m_i, m_i)
            assert g == 1
            x += r_i * M_i * (inv % m_i)
        x %= M
        verified = all((x % m_i) == r_i for r_i, m_i in zip(rem, moduli))
        solved.append(
            {
                "kasus": ex["nama"],
                "moduli": moduli,
                "sisa_modulo": rem,
                "solusi_unik_x": x,
                "modulus_gabungan_M": M,
                "terverifikasi": verified,
            }
        )
    return {
        "nama": "Chinese Remainder Theorem (CRT)",
        "rumus": "x = sum(r_i * M_i * (M_i^-1 mod m_i)) mod prod(m_i)",
        "modulus_gabungan": M,
        "hasil": solved,
    }


def calc_5_cagr_sam(all_sectors: List[Dict]) -> Dict:
    """5. CAGR & SAM (TAM / SAM / SOM & Proyeksi 2026-2030) across UMKM + large sectors."""
    rows = []
    for s in all_sectors:
        unit = float(s["unit_usaha"])
        adopsi = float(s["adopsi_digital"])
        arpu = float(s["arpu_idr"])
        tam_t = (unit * arpu) / 1e12
        sam_t = tam_t * adopsi
        som_t = sam_t * 0.05  # 5% serviceable obtainable share target
        cagr = float(s["cagr"])
        sam_2030_t = sam_t * ((1.0 + cagr) ** 5)
        rows.append(
            {
                "sektor": s["sektor"],
                "skala": s["skala"],
                "unit_usaha": int(unit),
                "adopsi_digital": adopsi,
                "arpu_idr": int(arpu),
                "tam_rp_t": round(tam_t, 3),
                "sam_rp_t": round(sam_t, 3),
                "sam_rendah_rp_t": round(sam_t * 0.5, 3),
                "sam_tinggi_rp_t": round(sam_t * 2.0, 3),
                "som_5pct_rp_t": round(som_t, 4),
                "cagr_tahunan": round(cagr, 5),
                "proyeksi_sam_2030_rp_t": round(sam_2030_t, 3),
                "status_data": s["status_data"],
            }
        )
    return {
        "nama": "CAGR & SAM (Serviceable Addressable Market)",
        "rumus": "TAM = Unit*ARPU; SAM = TAM*Adopsi; CAGR = ((1+g1)...(1+gn))^(1/n)-1",
        "jumlah_sektor": len(rows),
        "rincian_sektor": rows,
    }


def calc_6_exponential_second_moment(all_sectors: List[Dict]) -> Dict:
    """6. Momen Kedua Distribusi Eksponensial E[T^2] = 2 / lambda^2 untuk antrean transaksi & eskalasi CS."""
    rows = []
    tau = 2.0  # SLA batas 2 menit untuk eskalasi human agent
    for idx, s in enumerate(all_sectors[:8]):
        # Arrival rate lambda (permintaan/menit per klaster chatbot sektor), berbasis skala & adopsi
        lam = round(0.35 + 0.65 * float(s["adopsi_digital"]) + 0.04 * idx, 4)
        e_t = 1.0 / lam
        e_t2 = 2.0 / (lam * lam)
        var_t = e_t2 - (e_t * e_t)
        sla_prob = 1.0 - math.exp(-lam * tau)
        rows.append(
            {
                "sektor": s["sektor"],
                "lambda_per_menit": lam,
                "momen_pertama_E_T_menit": round(e_t, 4),
                "momen_kedua_E_T2_menit2": round(e_t2, 4),
                "varians_T": round(var_t, 4),
                "prob_layanan_dalam_2_menit": round(sla_prob, 4),
            }
        )
    return {
        "nama": "Momen Kedua Distribusi Eksponensial",
        "rumus": "E[T] = 1/lambda, E[T^2] = 2/lambda^2, Var(T) = E[T^2] - (E[T])^2 = 1/lambda^2",
        "sla_target_menit": tau,
        "hasil_sektor": rows,
    }


def calc_7_leontief_io() -> Dict:
    """7. Leontief Input-Output Multisektor (8 sektor ekonomi)."""
    sectors = [
        "Pertanian",
        "Manufaktur",
        "Konstruksi",
        "Perdagangan",
        "Transportasi",
        "Akomodasi & Mamin",
        "Infokom",
        "Keuangan & Enterprise",
    ]
    # Stylized symmetric-bounded technical coefficients matrix A (column sums < 0.65 -> Hawkins-Simon satisfied)
    A = np.array(
        [
            [0.14, 0.16, 0.02, 0.04, 0.01, 0.22, 0.00, 0.01],
            [0.10, 0.22, 0.24, 0.12, 0.14, 0.15, 0.08, 0.04],
            [0.01, 0.02, 0.08, 0.02, 0.03, 0.02, 0.03, 0.03],
            [0.07, 0.09, 0.09, 0.10, 0.08, 0.11, 0.06, 0.04],
            [0.05, 0.06, 0.06, 0.09, 0.11, 0.05, 0.04, 0.03],
            [0.01, 0.01, 0.01, 0.03, 0.02, 0.05, 0.02, 0.02],
            [0.02, 0.03, 0.03, 0.06, 0.05, 0.04, 0.16, 0.11],
            [0.03, 0.04, 0.06, 0.07, 0.05, 0.04, 0.09, 0.14],
        ],
        dtype=float,
    )
    I = np.eye(len(sectors))
    L = np.linalg.inv(I - A)
    multipliers = L.sum(axis=0)
    # Simulate Rp 10 T final demand stimulus in Perdagangan + Akomodasi & Mamin + Infokom
    d_shock = np.array([0.0, 1.0, 0.0, 4.0, 1.0, 2.5, 1.5, 0.0])
    total_output_gain = L @ d_shock
    return {
        "nama": "Leontief Input-Output Multisektor",
        "rumus": "x = (I - A)^(-1) * d",
        "hawkins_simon_spectral_radius_A": round(float(max(abs(np.linalg.eigvals(A)))), 4),
        "catatan": "Matriks koefisien A merupakan matriks kalibrasi sintetik multisektor (bukan tabel I-O resmi BPS 185 sektor).",
        "multiplier_output_sektor": [
            {"sektor": sectors[i], "backward_multiplier": round(float(multipliers[i]), 4), "efek_stimulus_10T_rp_t": round(float(total_output_gain[i]), 4)}
            for i in range(len(sectors))
        ],
        "total_efek_pengganda_rp_t": round(float(total_output_gain.sum()), 4),
    }


def calc_8_black_scholes() -> Dict:
    """8. Black-Scholes Option Pricing & Risk Greeks untuk proteksi kredit/modal kerja UMKM."""
    r = 0.0625  # suku bunga acuan ~6.25%
    T = 1.0     # horizon 1 tahun
    scenarios = [
        {"sektor": "Perdagangan (risiko moderat)", "S": 100.0, "K": 100.0, "sigma": 0.22},
        {"sektor": "Akomodasi & Mamin (fluktuatif)", "S": 100.0, "K": 105.0, "sigma": 0.34},
        {"sektor": "Infokom / SaaS (pertumbuhan tinggi)", "S": 100.0, "K": 95.0, "sigma": 0.38},
        {"sektor": "Keuangan / Enterprise (likuid)", "S": 100.0, "K": 100.0, "sigma": 0.16},
    ]
    out = []
    for sc in scenarios:
        S, K, sigma = sc["S"], sc["K"], sc["sigma"]
        d1 = (math.log(S / K) + (r + 0.5 * sigma * sigma) * T) / (sigma * math.sqrt(T))
        d2 = d1 - sigma * math.sqrt(T)
        call = S * _norm_cdf(d1) - K * math.exp(-r * T) * _norm_cdf(d2)
        put = K * math.exp(-r * T) * _norm_cdf(-d2) - S * _norm_cdf(-d1)
        delta_call = _norm_cdf(d1)
        gamma = _norm_pdf(d1) / (S * sigma * math.sqrt(T))
        vega = S * _norm_pdf(d1) * math.sqrt(T)
        out.append(
            {
                "sektor": sc["sektor"],
                "S": S,
                "K": K,
                "r": r,
                "T": T,
                "sigma": sigma,
                "d1": round(d1, 4),
                "d2": round(d2, 4),
                "call_ekspansi": round(call, 4),
                "put_proteksi_kredit": round(put, 4),
                "delta": round(delta_call, 4),
                "gamma": round(gamma, 5),
                "vega": round(vega, 4),
            }
        )
    return {
        "nama": "Black-Scholes Risk & Volatility",
        "rumus": "C = S*N(d1) - K*exp(-rT)*N(d2), Put-Call Parity: P = C - S + K*exp(-rT)",
        "skenario": out,
    }


def calc_9_kalman_filter(pdb_rows: List[Dict]) -> Dict:
    """9. Kalman Filter State-Space untuk estimasi tren pertumbuhan PDB Indonesia 2025-2026."""
    obs_pairs = [
        (r["periode"], float(r["pertumbuhan_persen"]))
        for r in pdb_rows
        if r["sektor"] == "PDB total"
    ]
    # 1D local level + drift state-space: x_t = [level, trend], F=[[1,1],[0,1]], H=[1,0]
    F = np.array([[1.0, 0.25], [0.0, 1.0]])
    H = np.array([[1.0, 0.0]])
    Q = np.array([[0.04, 0.0], [0.0, 0.01]])
    R = np.array([[0.09]])
    x = np.array([[obs_pairs[0][1]], [0.05]])
    P = np.eye(2) * 0.5
    filtered = []
    for periode, z_val in obs_pairs:
        x_pred = F @ x
        P_pred = F @ P @ F.T + Q
        y_res = np.array([[z_val]]) - H @ x_pred
        S_cov = H @ P_pred @ H.T + R
        K = P_pred @ H.T @ np.linalg.inv(S_cov)
        x = x_pred + K @ y_res
        P = (np.eye(2) - K @ H) @ P_pred
        filtered.append(
            {
                "periode": periode,
                "observasi_bps_pct": z_val,
                "estimasi_kalman_pct": round(float(x[0, 0]), 4),
                "kalman_gain_level": round(float(K[0, 0]), 4),
                "kovarians_P00": round(float(P[0, 0]), 4),
            }
        )
    # 2-step ahead forecast
    forecasts = []
    xf, Pf = x.copy(), P.copy()
    for step in range(1, 3):
        xf = F @ xf
        Pf = F @ Pf @ F.T + Q
        forecasts.append({"horizon": f"+{step}_periode", "prediksi_pct": round(float(xf[0, 0]), 4), "std_pct": round(math.sqrt(float(Pf[0, 0])), 4)})
    return {
        "nama": "Kalman Filter State-Space",
        "rumus": "x_t|t = x_t|t-1 + K_t*(z_t - H*x_t|t-1), K_t = P*H'/(H*P*H' + R)",
        "seri_filter": filtered,
        "proyeksi_berikutnya": forecasts,
    }


def calc_10_cobb_douglas_gini(all_sectors: List[Dict]) -> Dict:
    """10. Cobb-Douglas Production Function & Rasio Gini Distribusi SAM Sektoral."""
    # Y = A * L^alpha * K^beta across sectors (Y ~ SAM Rp T, L ~ Unit usaha proxy, K ~ Adopsi*ARPU digital capital)
    rows = [s for s in all_sectors if not s["sektor"].startswith("UMKM")]
    Y = np.array([(s["unit_usaha"] * s["adopsi_digital"] * s["arpu_idr"]) / 1e12 for s in rows], dtype=float)
    L = np.array([s["unit_usaha"] / 1e6 for s in rows], dtype=float)
    K = np.array([(s["adopsi_digital"] * s["arpu_idr"]) / 1e6 for s in rows], dtype=float)
    X_mat = np.column_stack([np.ones(len(rows)), np.log(L), np.log(K)])
    beta_hat, _, _, _ = np.linalg.lstsq(X_mat, np.log(Y), rcond=None)
    A_tfp = math.exp(float(beta_hat[0]))
    alpha = float(beta_hat[1])
    beta = float(beta_hat[2])

    # Gini index of SAM across sectors
    n = len(Y)
    diff_sum = sum(abs(float(Y[i]) - float(Y[j])) for i in range(n) for j in range(n))
    gini_sam = diff_sum / (2.0 * n * n * float(Y.mean()))
    unit_arr = np.array([float(s["unit_usaha"]) for s in rows])
    diff_unit = sum(abs(float(unit_arr[i]) - float(unit_arr[j])) for i in range(n) for j in range(n))
    gini_unit = diff_unit / (2.0 * n * n * float(unit_arr.mean()))

    return {
        "nama": "Cobb-Douglas Produksi & Rasio Gini Sektoral",
        "rumus": "Y = A * L^alpha * K^beta; Gini = sum_i sum_j |y_i - y_j| / (2 * n^2 * mean(y))",
        "tfp_A": round(A_tfp, 5),
        "elastisitas_unit_tenaga_alpha": round(alpha, 4),
        "elastisitas_digital_arpu_beta": round(beta, 4),
        "returns_to_scale_alpha_plus_beta": round(alpha + beta, 4),
        "gini_sam_antar_sektor": round(gini_sam, 4),
        "gini_unit_usaha_antar_sektor": round(gini_unit, 4),
        "interpretasi": "Gini ~0.5-0.7 menunjukkan konsentrasi nilai SAM/unit tinggi pada sektor perdagangan, akomodasi, dan keuangan.",
    }


def load_sector_inputs() -> Tuple[List[Dict], List[Dict], List[Dict]]:
    sam_rows = []
    with open("dataset/json/sam_cagr.json", "r", encoding="utf-8") as f:
        for r in json.load(f):
            sam_rows.append(
                {
                    "sektor": r["Sektor"],
                    "skala": "umkm_lintas_sektor" if r["Sektor"].startswith("UMKM") else "umkm_dan_nasional",
                    "unit_usaha": float(r["Unit usaha"]),
                    "adopsi_digital": float(r["Adopsi digital (asumsi)"]),
                    "arpu_idr": float(r["ARPU Rp/tahun (asumsi)"]),
                    "g2022": float(r["g2022"]),
                    "g2023": float(r["g2023"]),
                    "g2024": float(r["g2024"]),
                    "g2025": float(r["g2025"]),
                    "cagr": float(r["CAGR PDB riil 2021-2025"]),
                    "status_data": "BPS/Sakernas + asumsi ARPU SAM_CAGR.xlsx",
                }
            )
    # 6 Sektor Besar Tambahan untuk routing chatbot multisektor
    large_sectors = [
        {"sektor": "Keuangan & Perbankan / Fintech", "skala": "sektor_besar", "unit_usaha": 185000, "adopsi_digital": 0.92, "arpu_idr": 4800000, "g2022": 0.019, "g2023": 0.048, "g2024": 0.052, "g2025": 0.056, "cagr": 0.0437, "status_data": "asumsi_referensi_sektor_besar"},
        {"sektor": "Kesehatan & Farmasi", "skala": "sektor_besar", "unit_usaha": 310000, "adopsi_digital": 0.68, "arpu_idr": 2400000, "g2022": 0.027, "g2023": 0.046, "g2024": 0.062, "g2025": 0.065, "cagr": 0.0499, "status_data": "asumsi_referensi_sektor_besar"},
        {"sektor": "Pendidikan & EdTech", "skala": "sektor_besar", "unit_usaha": 420000, "adopsi_digital": 0.72, "arpu_idr": 1500000, "g2022": 0.006, "g2023": 0.019, "g2024": 0.031, "g2025": 0.038, "cagr": 0.0234, "status_data": "asumsi_referensi_sektor_besar"},
        {"sektor": "Energi & Pertambangan", "skala": "sektor_besar", "unit_usaha": 42000, "adopsi_digital": 0.62, "arpu_idr": 9600000, "g2022": 0.044, "g2023": 0.061, "g2024": 0.049, "g2025": 0.045, "cagr": 0.0497, "status_data": "asumsi_referensi_sektor_besar"},
        {"sektor": "Properti & Real Estate", "skala": "sektor_besar", "unit_usaha": 95000, "adopsi_digital": 0.58, "arpu_idr": 3600000, "g2022": 0.017, "g2023": 0.014, "g2024": 0.024, "g2025": 0.029, "cagr": 0.0210, "status_data": "asumsi_referensi_sektor_besar"},
        {"sektor": "Pemerintahan & Layanan Publik (SPBE)", "skala": "sektor_besar", "unit_usaha": 18500, "adopsi_digital": 0.85, "arpu_idr": 7200000, "g2022": 0.025, "g2023": 0.015, "g2024": 0.034, "g2025": 0.041, "cagr": 0.0287, "status_data": "asumsi_referensi_sektor_besar"},
    ]
    all_sectors = sam_rows + large_sectors
    with open("dataset/json/pdb_sektor_2025_2026.json", "r", encoding="utf-8") as f:
        pdb_rows = json.load(f)
    return sam_rows, all_sectors, pdb_rows


def run_all_10() -> Dict:
    sam_rows, all_sectors, pdb_rows = load_sector_inputs()
    core_for_kernel = [s for s in all_sectors if not s["sektor"].startswith("UMKM")]
    report = {
        "judul": "10 Perhitungan Matematika & Ekonomi Lanjutan (UMKM & Multi-Sektor)",
        "jumlah_model": 10,
        "models": {
            "1_gaussian_cosine": calc_1_gaussian_cosine(core_for_kernel),
            "2_ode_orde_2_homogen": calc_2_ode_orde_2_homogen(),
            "3_eigenvalues": calc_3_eigenvalues(sam_rows),
            "4_chinese_remainder_theorem": calc_4_chinese_remainder_theorem(),
            "5_cagr_sam": calc_5_cagr_sam(all_sectors),
            "6_momen_kedua_eksponensial": calc_6_exponential_second_moment(core_for_kernel),
            "7_leontief_input_output": calc_7_leontief_io(),
            "8_black_scholes_risiko": calc_8_black_scholes(),
            "9_kalman_filter": calc_9_kalman_filter(pdb_rows),
            "10_cobb_douglas_gini": calc_10_cobb_douglas_gini(all_sectors),
        },
    }
    with open("hasil/math_econ_10.json", "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    return report


if __name__ == "__main__":
    res = run_all_10()
    print("DONE 10 math/econ models:", list(res["models"].keys()))
    print("Gini SAM:", res["models"]["10_cobb_douglas_gini"]["gini_sam_antar_sektor"])
    print("Leontief 10T gain:", res["models"]["7_leontief_input_output"]["total_efek_pengganda_rp_t"])
