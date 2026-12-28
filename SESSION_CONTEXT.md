# SESSION_CONTEXT.md — Indeks Cepat Proyek Research AI Model

> Baca file ini + `hasil/metrik.json` di awal setiap sesi baru untuk menghemat token dan menjaga kualitas reasoning (5h limit). JANGAN baca seluruh file dataset mentah ke konteks.

## Repositori & Infrastruktur
- **Workspace**: `c:\Users\user\Research` (CPU i5-6300U 2-core, 7.7 GB RAM, tanpa GPU).
- **GitHub**: `https://github.com/staffNusscorp/research-ai-model.git` (SHA-256 git object format, branch `main`).
- **Vercel Scope**: `swandaru-6420` (`prj_NM47BOcKvplvMOm2RGaEyvhtSrfa`, URL produksi `https://research-ai-model.vercel.app`, build-time staging via `scripts/stage_vercel.mjs` ke `public/storage/` agar GitHub bebas duplikat + Node.js Serverless Functions `api/*.js`).
- **Google Drive Target**: `14Wp8npR4bcBuFYkpWVfNJivKg0XJa6hR` (ZERO-DUPLICATION: STRICTLY `.csv`, `.xlsx`, `.jsonl`, `.wav` — DILARANG upload `.py`/code/.json/.md):
  - `01_Pipeline_11_Tahap_NTP_MTP_dan_Alignment`: `12nK10iMPk5FXI5H2w4dsmW7XCIv3P5uX` (15 file)
  - `02_Quantized_Checkpoints_Q4KM_FP4FP8_NVFP4`: `1FUNfpYuAOgS6BRr2LJR7_PLiIW_L0aPW` (6 file)
  - `03_DSP_Physics_EM_dan_Audit_ZeroDup`: `1b4xD-PQJFCKfhev-MvyvmD6XS_8bbp6_` (6 file)
  - `04_Audio_Manifest_dan_QC_Worker`: `18nNMcRRQ4j91bosAfG9x99QoaK59jlqS` (18 file)
  - `05_Audio_WAV_Output_Khusus_NoDenoise`: `10pBRvI3t17wa7qMfFKwlLRDijai7adnP` (83 `.wav`, tanpa denoise):
    - `01_human_atika88_11class`: `1Xp1jSp2kXY2Enaq3sxGdPD-5v9_OTBcS` (22 `.wav`)
    - `02_human_fleurs_id`: `1vXIfwB0F6NcPXhf6hdXhz7x1uMCfjBn8` (11 `.wav`)
    - `03_umkm_8sektor_sintetis`: `1Hg-rktqYmC6l9irM002snrvDe-hyZMAn` (28 `.wav`)
    - `04_sektor_besar_human_agent_chatbot`: `1U356rqDSW6h8ruZ6dq3ncc3iETFz3_Wc` (12 `.wav`)
    - `05_nusax_alignment_ekonomi`: `1tqZAbpVNC-OZtuvw8YlS3Km58XO2Wd63` (10 `.wav`)
  - `06_Human_Agent_Chatbot_Sektoral`: `16S513xrRQH2J8sSOV9kuvvLwv0G-xsyS` (6 file)
  - `07_Matematika_Ekonomi_10_Lanjutan`: `1la9BfCkyjWWMDic-p9Z4YuoV4qvK9aqC` (12 file)
  - `08_Katalog_NusaX_dan_8Sektor`: `10cmJsY4PMfHzOawvR4s2nt4Xt_cnlYdh` (9 file)
- **Keamanan**: `NVIDIA_BUILD_API_KEY`, `NVIDIA_DECISION_API_KEY`, dan `NVIDIA_COSMOS_API_KEY` tersimpan hanya di `.env` (gitignored & vercelignored). Hanya teks berlisensi terbuka (`CC BY-SA` / `CC BY 4.0`) atau `SINTETIS` yang dikirim ke NVIDIA API.

## Peta File Inti
- `looped_transformer.py`: PyTorch Looped Transformer (`K=3`, `d=64`, `4` heads, RoPE, Sparse MoE 4 experts top-2, per-loop KV caching, Continuous Batching scheduler, JEPA EMA, REPA).
- `quantized_checkpoints.py`: Kuantisasi & evaluasi `Q4_K_M`, `FP4 + FP8 Mixed` (E2M1+E4M3), dan `NVFP4` (microscaling 2-level) pada checkpoint `hasil/looped_transformer.pt` → `hasil/checkpoints/` & `hasil/quantized_checkpoints_eval.json`.
- `ntp_mtp_experiments.py`: Eksperimen terkontrol **NTP** (human-agent chatbot/klasifikasi) vs **MTP ($K=4$)** (multi-horizon 8 sektor & manifest) → `hasil/ntp_mtp_experiments.json`.
- `speech_dsp_physics_em.py`: Validasi numerik & Python untuk Bagian 2–12 Prompt Ilmiah (Storage, TTS Mel/STFT/LSGAN, ASR CTC/Attention, Akustik 343 m/s & SPL, DSP Nyquist/Quantization SNR/STFT/Mel/SNR/Resampling, Maxwell/Faraday/Lorentz/Kondenser/Osilator Diafragma, Full-Duplex Latensi/RTF/Buffer, Adam, CosSim/MOS) → `hasil/speech_dsp_physics_em.json`.
- `audio_pipeline.py` & `audio_qc_and_dedup.py`: Konversi seluruh dataset teks menjadi audio + kurasi 84 kandidat → **QC Worker** meloloskan **83 `.wav`** 16kHz mono PCM **tanpa denoise** (`denoise_applied: false`, `1` duplikat ditolak) ke `audio_wav_qc/01..05/` + unified JSONL manifest.
- `audit_dedup.py` & `ekspor.py`: Audit SHA-256 (`PASS_ZERO_DUPLICATION`: 83 WAV unik, 72 file dataset unik, 0 duplikat Git `public/`) & sinkronisasi `dataset/{csv,json,jsonl,xlsx}/`.
- `nvidia_pipeline.py`: Probe `nemotron-3.5-decision-8b` (`/v1/systemone`), `cosmos3-nano` (`/v1/cosmos/nvidia/cosmos3-nano`), `nemotron-3-nano-omni` (audio STT), & `nemotron-3.5-lightning-30b-a3b`.
- `math_econ_10.py` & `pipeline.py`: 10 model matematika-ekonomi & orkestrator 11 tahap ML.
- `RESEARCH_SPEECH_INTELLIGENCE.md`: Monograf riset ilmiah lengkap (Bagian 1–18, 8 diagram Mermaid, derivasi & analisis dimensional).
- `scripts/stage_vercel.mjs` + `api/{health,datasets,metrics,math,sector-route}.js` + `public/index.html` + `vercel.json`: Portal data & storage Vercel build-time.

## Dataset (24 Tabel Unik di `dataset/` + 83 `.wav` QC Tanpa Denoise di `audio_wav_qc/`)
`pdb_sektor_2025_2026`, `statistik_umkm_2025_2026`, `katalog_dataset`, `nusax_sentimen`, `sintetis_8sektor`, `preferensi_dpo_sintetis`, `spesifikasi_alignment`, `sam_cagr`, `asr_umkm_indonesia`, `asr_lexicon_normalisasi`, `sektor_routing_context`, `chatbot_dialog_sektoral`, `nemotron_klasifikasi`, `math_econ_10_ringkasan`, `pipeline_11_tahap_metrik`, `quantized_checkpoints_eval`, `quantized_checkpoints_layers`, `audio_asr_trained_dataset`, `audio_asr_eval_summary`, `ntp_vs_mtp_ablation`, `speech_dsp_physics_summary`, `audio_unified_manifest`, `qc_worker_audio_report`, `audit_keseluruhan_dedup`.
