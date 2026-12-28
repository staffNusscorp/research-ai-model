# Paket Riset AI UMKM & Multi-Sektor Indonesia (NussCorp)

Repositori riset, korpus, pipeline 11 tahap berbasis **Looped Transformer** (PyTorch), integrasi **NVIDIA Build**, persiapan **ASR Bahasa Indonesia UMKM**, **Human Agent Chatbot Routing Context Sektoral** (8 sektor UMKM + 6 sektor besar), serta **10 Perhitungan Matematika & Ekonomi Lanjutan**.

## Menjalankan Secara Lokal (CPU-friendly)
```bash
pip install -r requirements-ml.txt
cp .env.example .env   # isi NVIDIA_BUILD_API_KEY & NVIDIA_DECISION_API_KEY secara lokal
python math_econ_10.py
python nvidia_pipeline.py
python pipeline.py
python ekspor.py
```

## Ringkasan 11 Tahap Pipeline (`pipeline.py` & `looped_transformer.py`)
1. **Pre-train**: Looped Transformer PyTorch (`K=3` loop bobot bersama) pada NusaX CC BY-SA (`valid loss 4.1325 → 2.0223`, perplexity `62.33 → 7.56`).
2. **Labelling (Split 3 & 3 Metode + Fitting / Upper-Fitting)**: Split `train/valid/test` (`500/100/400` NusaX; `822/174/184` domain terstratifikasi), 3 metode (Weak Lexicon `0.6526` F1, TF-IDF `0.7558` F1, NVIDIA Nemotron `0.7380` F1 pada sampel 23 terklasifikasi), serta kurva fitting `C=0.05` (underfitting) → `C=1.0..5.0` (optimal fit) → `C=100.0` (upper-fitting overfit).
3. **Validation**: Kebocoran antar-split `0`, duplikat sintetis/ASR/chatbot `0`, PII NusaX `0`.
4. **Mid-training**: Adaptasi domain UMKM/ASR/Chatbot + 25% replay buffer umum (`loss domain 2.2264 → 0.8859`, menjaga `loss umum 2.2926`).
5. **Post-training**: Multi-task head sentimen (`0.469` F1 vs TF-IDF `0.7558`) & routing 14 sektor (`66.85%` akurasi test).
6. **Safety, Guardrails & World Model**: Redaksi PII UU PDP 27/2022 (`8/8` uji lulus) + probe NVIDIA Decision (`/v1/systemone` tercatat `400 DEGRADED` saat uji, fallback ke `nemotron-3.5-lightning-30b-a3b`).
7. **Synthetics & Text Data**: `1.000` NusaX nyata + `1.152` sintetis 8 sektor + `18` ASR UMKM + `28` dialog chatbot 14 sektor (berlabel `SINTETIS` / `CC BY-SA 4.0`).
8. **Alignment Model Data**: Spesifikasi 4 aturan & 216 pasangan DPO (margin implisit `0.0 → 0.88708`).
9. **Reinforcement Learning**: Q-learning restok warung `Rp 13.890,54/hari` vs aturan tetap `Rp 12.737,80/hari`.
10. **Looped Transformer**: RoPE + Sparse MoE (4 expert top-2) + per-loop KV Caching + Continuous Batching (`100%` efisiensi token vs `29.01%` padding statis) + JEPA (`-0.0239 → 0.7652`) + REPA (`-0.0206 → 0.6052`).
11. **RLHF**: Bradley-Terry reward model + optimasi policy berpenalti KL (`0.6768`), disertai catatan bahwa preferensi sintetis membutuhkan >=2 penilai manusia sebelum produksi.

## 10 Perhitungan Matematika & Ekonomi Lanjutan (`math_econ_10.py`)
1. Gaussian-Cosine Kernel (`K(x,y)`)
2. ODE Orde 2 Homogen (`a*y'' + b*y' + c*y = 0`, 3 rezim akar)
3. Eigenvalues & Eigenvectors (dekomposisi spektral pertumbuhan sektor)
4. Chinese Remainder Theorem (CRT sharding & batching cyclic mod 5005)
5. CAGR & SAM (TAM/SAM/SOM + proyeksi 2026–2030 untuk 8 UMKM + 6 sektor besar)
6. Momen Kedua Distribusi Eksponensial (`E[T^2] = 2/lambda^2`)
7. Leontief Input-Output Multisektor (`(I - A)^-1`, efek stimulus Rp 10 T = Rp 21,93 T)
8. Black-Scholes Risk & Volatility (`C, P, d1, d2, Delta, Gamma, Vega`)
9. Kalman Filter State-Space (filter & prediksi PDB Indonesia)
10. Cobb-Douglas Produksi & Rasio Gini Sektoral (`Gini SAM = 0.5265`)

## Endpoint Portal Vercel
- `/` — Portal web interaktif & unduhan dataset (CSV, JSON, JSONL, XLSX)
- `/api/health`, `/api/datasets`, `/api/metrics`, `/api/math`, `/api/sector-route`
