# SESSION_CONTEXT.md — Indeks Cepat Proyek Research AI Model

> Baca file ini + `hasil/metrik.json` di awal setiap sesi baru untuk menghemat token dan menjaga kualitas reasoning (5h limit). JANGAN baca seluruh file dataset mentah ke konteks.

## Repositori & Infrastruktur
- **Workspace**: `c:\Users\user\Research` (CPU i5-6300U 2-core, 7.7 GB RAM, tanpa GPU).
- **GitHub**: `https://github.com/staffNusscorp/research-ai-model.git` (SHA-256 git object format, branch `main`).
- **Vercel Scope**: `swandaru-6420` (`prj_NM47BOcKvplvMOm2RGaEyvhtSrfa`, URL produksi `https://research-ai-model.vercel.app`, build-time staging via `scripts/stage_vercel.mjs` ke `public/storage/` agar GitHub bebas duplikat + Node.js Serverless Functions `api/*.js`).
- **Google Drive Target**: `14Wp8npR4bcBuFYkpWVfNJivKg0XJa6hR` (ZERO-DUPLICATION & LICENSE-SAFE: STRICTLY `.csv`, `.xlsx`, `.jsonl`, `.wav` — DILARANG upload `.py`/code/.json/.md maupun audio NC/MagicData):
  - `01_Pipeline_11_Tahap_NTP_MTP_dan_Alignment`: `12nK10iMPk5FXI5H2w4dsmW7XCIv3P5uX` (15 file)
  - `02_Quantized_Checkpoints_Q4KM_FP4FP8_NVFP4`: `1FUNfpYuAOgS6BRr2LJR7_PLiIW_L0aPW` (9 file)
  - `03_DSP_Physics_EM_dan_Audit_ZeroDup`: `1b4xD-PQJFCKfhev-MvyvmD6XS_8bbp6_` (6 file)
  - `04_Audio_Manifest_dan_QC_Worker`: `18nNMcRRQ4j91bosAfG9x99QoaK59jlqS` (45 file)
  - `05_Audio_WAV_Output_Khusus_NoDenoise`: `10pBRvI3t17wa7qMfFKwlLRDijai7adnP` (155 `.wav`, tanpa denoise):
    - `01_human_atika88_11class`: `1Xp1jSp2kXY2Enaq3sxGdPD-5v9_OTBcS` (22 `.wav`, historis saja — dikecualikan dari retraining non-Atika88)
    - `02_human_fleurs_id`: `1vXIfwB0F6NcPXhf6hdXhz7x1uMCfjBn8` (11 `.wav`)
    - `03_umkm_8sektor_sintetis`: `1Hg-rktqYmC6l9irM002snrvDe-hyZMAn` (28 `.wav`, diperbarui prosodi/koma/jeda)
    - `04_sektor_besar_human_agent_chatbot`: `1U356rqDSW6h8ruZ6dq3ncc3iETFz3_Wc` (12 `.wav`, ekspansi singkatan + prosodi)
    - `05_nusax_alignment_ekonomi`: `1tqZAbpVNC-OZtuvw8YlS3Km58XO2Wd63` (10 `.wav`, pelafalan angka natural + jeda)
    - `06_human_openslr41_javanese_ccbysa`: `1mzhl-qIlxbH3ISPMk4Yk-24aYMVwUyc8` (40 `.wav`, `CC BY-SA 4.0`)
    - `07_tts_mudah_dipahami_umkm_sintetis`: `1AUfLAFkaNoxEUhxYbsLHFDA_11o4Z-dd` (20 `.wav`: `fd_prosody_tts_01..06` pengganti Griffin-Lim + 14 `clear_tts_*`)
    - `08_full_duplex_dialog_interupsi_jernih`: `141P6o2PWRnfx-b3ZDMRuClQB370ipfP7` (12 `.wav` Full-Duplex turn + barge-in `<40ms`)
  - `06_Human_Agent_Chatbot_Sektoral`: `16S513xrRQH2J8sSOV9kuvvLwv0G-xsyS` (6 file)
  - `07_Matematika_Ekonomi_10_Lanjutan`: `1la9BfCkyjWWMDic-p9Z4YuoV4qvK9aqC` (12 file)
  - `08_Katalog_NusaX_dan_8Sektor`: `10cmJsY4PMfHzOawvR4s2nt4Xt_cnlYdh` (9 file)
- **Korpus Lokal Non-Komersial / Gated (`internal_audio_nc/`, terisolasi di `.gitignore` & `.vercelignore`)**:
  - `INDspeech02 TELDIALOG` (`CC BY-NC-SA 4.0`): 100 template + 36 `.wav` lokal.
  - `ASR-SIndoDuSC` (`MagicData No-Redistribution`): 3.296 indeks penuh + 36 `.wav` lokal.
  - `ASR-IndoCSC` (`MagicData No-Redistribution`): 2.947 giliran + 24 `.wav` lokal.
  - `BabelSpeech Indonesian Colloquial` (`401 HF`) & `Common Voice Indonesian 28.0` (`401 MDC`): skrip siap pakai di `ingest_gated_corpora.py`.
- **Keamanan**: `NVIDIA_BUILD_API_KEY`, `NVIDIA_DECISION_API_KEY`, dan `NVIDIA_COSMOS_API_KEY` tersimpan hanya di `.env` (gitignored & vercelignored). Hanya teks berlisensi terbuka (`CC BY-SA` / `CC BY 4.0`) atau `SINTETIS` yang dikirim ke NVIDIA API.

## Peta File Inti
- `extract_4_corpora.py` & `ingest_gated_corpora.py`: Ekstraksi HTTP Range 1-RTT (`OpenSLR 41`, `INDspeech02`, `ASR-SIndoDuSC`, `ASR-IndoCSC`) + ingest drop-in untuk `BabelSpeech` & `Common Voice 28.0`.
- `finetune_stt_whisper.py` & `gpu_full_finetune_whisper_vits.py`: Full end-to-end CPU fine-tuning `openai-whisper tiny` (`37.18M` params) bebas Atika88 + resep skala GPU CUDA 24GB (`Whisper-small` / `MMS-TTS`).
- `train_neural_tts_and_clear_speech.py`: Pelatihan PyTorch `IndonesianMelTTS` (`269K` params) + Griffin-Lim vocoder & generasi suara Indonesia jelas `SINTETIS` + audit STT *roundtrip*.
- `full_duplex_trainer.py` & `regenerate_natural_full_duplex_wavs.py`: Pelatihan PyTorch `FullDuplexTurnAndProsodyNet` pada frame streaming `20 ms` (`acc 1.0`, `RTF 0.00485`) + pembaruan 82 `.wav` berprosodi tanda baca jernih (menghapus Griffin-Lim robotik & menambah 12 dialog barge-in di `08_full_duplex_dialog_interupsi_jernih`).
- `retrain_non_atika88.py`: Retraining klasifikasi akustik & kuantisasi (`FP32`, `Q4_K_M`, `FP4+FP8 Mixed`, `NVFP4`) pada `229` klip bebas Atika88 → `hasil/retrain_non_atika88_eval.json`.
- `looped_transformer.py`: PyTorch Looped Transformer (`K=3`, `d=64`, `4` heads, RoPE, Sparse MoE 4 experts top-2, per-loop KV caching, Continuous Batching scheduler, JEPA EMA, REPA).
- `quantized_checkpoints.py`: Kuantisasi & evaluasi `Q4_K_M`, `FP4 + FP8 Mixed` (E2M1+E4M3), dan `NVFP4` (microscaling 2-level) pada checkpoint `hasil/looped_transformer.pt`.
- `ntp_mtp_experiments.py` & `speech_dsp_physics_em.py`: Eksperimen **NTP vs MTP ($K=4$)** + validasi numerik Bag. 2–12 (TTS/ASR/Akustik/DSP/Maxwell/Full-Duplex).
- `audio_pipeline.py`, `audio_qc_and_dedup.py`, `audit_dedup.py`, `ekspor.py`: Manifest terpadu (`155` WAV QC publik + `96` WAV NC lokal), audit SHA-256 `PASS_ZERO_DUPLICATION`, ekspor 34 tabel × 4 format.
- `nvidia_pipeline.py`, `math_econ_10.py`, `pipeline.py`, `RESEARCH_SPEECH_INTELLIGENCE.md`, `scripts/stage_vercel.mjs`, `api/*.js`.

## Dataset (34 Tabel Unik di `dataset/` + 155 `.wav` QC Tanpa Denoise di `audio_wav_qc/`)
`pdb_sektor_2025_2026`, `statistik_umkm_2025_2026`, `katalog_dataset`, `nusax_sentimen`, `sintetis_8sektor`, `preferensi_dpo_sintetis`, `spesifikasi_alignment`, `sam_cagr`, `asr_umkm_indonesia`, `asr_lexicon_normalisasi`, `sektor_routing_context`, `chatbot_dialog_sektoral`, `nemotron_klasifikasi`, `math_econ_10_ringkasan`, `pipeline_11_tahap_metrik`, `quantized_checkpoints_eval`, `quantized_checkpoints_layers`, `audio_asr_trained_dataset`, `audio_asr_eval_summary`, `ntp_vs_mtp_ablation`, `speech_dsp_physics_summary`, `audio_unified_manifest`, `qc_worker_audio_report`, `audit_keseluruhan_dedup`, `openslr41_javanese_full_index`, `corpora_ekstraksi_non_atika88`, `whisper_full_finetune_eval`, `whisper_sample_predictions`, `neural_tts_training_eval`, `tts_clear_trained_manifest`, `retrain_non_atika88_quantized`, `full_duplex_training_eval`, `tts_prosody_full_duplex_audit`, `tts_prosody_full_duplex_manifest`.
