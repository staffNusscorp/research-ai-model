# SESSION_CONTEXT.md — Indeks Cepat Proyek Research AI Model

> Baca file ini + `hasil/metrik.json` di awal setiap sesi baru untuk menghemat token dan menjaga kualitas reasoning (5h limit). JANGAN baca seluruh file dataset mentah ke konteks.

## Repositori & Infrastruktur
- **Workspace**: `c:\Users\user\Research` (CPU i5-6300U 2-core, 7.7 GB RAM, tanpa GPU).
- **GitHub**: `https://github.com/staffNusscorp/research-ai-model.git` (SHA-256 git object format, branch `main`).
- **Vercel Scope**: `swandaru-6420` (`prj_NM47BOcKvplvMOm2RGaEyvhtSrfa`, URL produksi `https://research-ai-model.vercel.app`, static `public/` + Node.js Serverless Functions `api/*.js`).
- **Google Drive Target**: `14Wp8npR4bcBuFYkpWVfNJivKg0XJa6hR` (STRICTLY `.csv`, `.xlsx`, `.jsonl`, `.wav` — DILARANG upload `.py`/code/.json/.md):
  - `01_Dataset_CSV_Terlatih`: `1qNtBK44OaXH9pm-Ab-XHdfaj34NwpNpH`
  - `02_Dataset_XLSX_Terlatih`: `1q8jcTo8k49om_H83vOmhSm6Wggw5-hxW`
  - `03_Dataset_JSONL_Terlatih`: `1MKmB2vAEenLZjE05LjbHwtNka2fxlDrN`
  - `04_Quantized_Checkpoints_Q4KM_FP4FP8_NVFP4`: `1FUNfpYuAOgS6BRr2LJR7_PLiIW_L0aPW`
  - `05_Pipeline_11_Tahap_dan_Alignment`: `12nK10iMPk5FXI5H2w4dsmW7XCIv3P5uX`
  - `06_ASR_Audio_WAV_NoDenoise_Indonesia`: `18nNMcRRQ4j91bosAfG9x99QoaK59jlqS` (`WAV_Atika88_11Class_Human_CC_BY`: `19UR_kr94NDtRVPvqDzhg3BeP8W6Qani2`, `WAV_FLEURS_Indonesia_Human_CC_BY`: `1aVPrtNSC74_SNaIzH-ZE4xrckCe0cISu`, `WAV_UMKM_8Sektor_SINTETIS`: `1qvC03p17ugcjbICMqRG0eCOQVmFcjASA`)
  - `07_Human_Agent_Chatbot_Sektoral`: `16S513xrRQH2J8sSOV9kuvvLwv0G-xsyS`
  - `08_Matematika_Ekonomi_10_Lanjutan`: `1la9BfCkyjWWMDic-p9Z4YuoV4qvK9aqC`
  - `09_Katalog_NusaX_dan_8Sektor`: `10cmJsY4PMfHzOawvR4s2nt4Xt_cnlYdh`
- **Keamanan**: `NVIDIA_BUILD_API_KEY` dan `NVIDIA_DECISION_API_KEY` tersimpan hanya di `.env` (gitignored & vercelignored). Hanya teks berlisensi terbuka (`CC BY-SA`) atau `SINTETIS` yang dikirim ke NVIDIA API.

## Peta File Inti
- `looped_transformer.py`: PyTorch Looped Transformer (`K=3`, `d=64`, `4` heads, RoPE, Sparse MoE 4 experts top-2, per-loop KV caching, Continuous Batching scheduler, JEPA EMA, REPA).
- `quantized_checkpoints.py`: Kuantisasi & evaluasi `Q4_K_M`, `FP4 + FP8 Mixed` (E2M1+E4M3), dan `NVFP4` (microscaling 2-level) pada checkpoint `hasil/looped_transformer.pt` → `hasil/checkpoints/` & `hasil/quantized_checkpoints_eval.json`.
- `audio_pipeline.py`: Kurasi 46 `.wav` Indonesia 16kHz mono **tanpa denoise** (`Atika88` 11-class CC BY 4.0, `Google FLEURS id_id` CC BY 4.0, `edge-tts` UMKM SINTETIS), ekstraksi MFCC/spektral, evaluasi `openai-whisper tiny` + `nvidia/nemotron-3-nano-omni`, & klasifikasi terkuantisasi.
- `nvidia_pipeline.py`: Probe `nvidia/nemotron-3.5-decision-8b` (`/v1/systemone`) + pengayaan `nvidia/nemotron-3.5-lightning-30b-a3b` (klasifikasi 24 sampel & 8 sektor ASR UMKM).
- `math_econ_10.py`: 10 perhitungan lanjutan (Gaussian-Cosine, ODE Orde 2 Homogen, Eigenvalues, CRT, CAGR & SAM, Momen Kedua Eksponensial, Leontief I-O, Black-Scholes, Kalman Filter, Cobb-Douglas & Gini).
- `pipeline.py`: Eksekutor 11 tahap ML (pre-train → labelling 3 split/3 metode/fitting → validation → mid-training+replay → post-training → safety/world model → synthetics → DPO alignment → RL Q-learning → Looped Transformer → RLHF KL).
- `ekspor.py`: Sinkronisasi 19 dataset + 46 `.wav` ke `dataset/{csv,json,jsonl,xlsx}/` dan `public/{dataset,hasil}/`.
- `api/{health,datasets,metrics,math,sector-route}.js` + `public/index.html` + `vercel.json`: Portal data store & simulator routing sektoral Vercel.

## Dataset (19 Tabel di `dataset/` & `public/dataset/` + 46 `.wav` Tanpa Denoise)
`pdb_sektor_2025_2026`, `statistik_umkm_2025_2026`, `katalog_dataset`, `nusax_sentimen`, `sintetis_8sektor`, `preferensi_dpo_sintetis`, `spesifikasi_alignment`, `sam_cagr`, `asr_umkm_indonesia`, `asr_lexicon_normalisasi`, `sektor_routing_context`, `chatbot_dialog_sektoral`, `nemotron_klasifikasi`, `math_econ_10_ringkasan`, `pipeline_11_tahap_metrik`, `quantized_checkpoints_eval`, `quantized_checkpoints_layers`, `audio_asr_trained_dataset`, `audio_asr_eval_summary`.
