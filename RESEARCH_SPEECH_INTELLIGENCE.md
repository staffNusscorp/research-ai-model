# Multilingual Human Speech Intelligence: Research & Engineering Monograph
**Proyek**: NussCorp UMKM & Multi-Sektor Indonesia (`staffNusscorp/research-ai-model`)  
**Lingkup**: ASR · Neural TTS · NTP vs MTP · Quantized Checkpoints (`Q4_K_M`, `FP4+FP8 Mixed`, `NVFP4`) · Full-Duplex · DSP · Acoustic Physics · Electromagnetic Transducers

---

## A. Arsitektur Sistem & Aliran Data Lengkap (8 Diagram Mermaid)

### 1. Pipeline Ingesti, Normalisasi, Manifest, & QC Worker Dataset
```mermaid
flowchart LR
    RAW["Sumber Data: CSV, XLSX, JSONL, WAV, HF Tar/Parquet"] --> NORM["Unicode & Text Normalization + Ekspansi Angka/Mata Uang"]
    NORM --> TTS["Neural TTS (edge-tts id-ID) -> WAV 16kHz 16-bit Mono (No Denoise)"]
    NORM --> MAN["Unified JSONL/CSV/XLSX Manifest (Schema + Provenance + Split)"]
    TTS --> MAN
    MAN --> QC["QC Worker: Header, RMS dBFS, Clipping, DC Offset, SHA-256 Dedup"]
    QC -->|PASS & Unik| OUT["Subfolder Khusus audio_wav_qc/<sektor_konteks>/"]
    QC -->|REJECT / Duplikat| REJ["Log Penolakan qc_worker_audio_report"]
```

### 2. Arsitektur Automatic Speech Recognition (ASR)
```mermaid
flowchart LR
    WAV["Raw Waveform x[n] 16kHz Mono"] --> STFT["STFT + Mel Filterbank (26-80 bins)"]
    STFT --> ENC["Acoustic Encoder (Whisper / CTC / RNN-T)"]
    ENC --> ATT["Encoder-Decoder Attention / Joint Network"]
    ATT --> DEC["Token Decoder + Language ID"]
    DEC --> TXT["Transkrip + Evaluasi WER / CER"]
```

### 3. Arsitektur Neural Text-to-Speech (TTS)
```mermaid
flowchart LR
    T["Teks Indonesia"] --> TN["Text Normalization (Rp, Akronim, Angka)"]
    TN --> G2P["Grapheme-to-Phoneme / Token Encoder"]
    G2P --> AM["Acoustic Model + Duration & Pitch (F0) Predictor"]
    AM --> MEL["Mel Spectrogram M_pred(t,f)"]
    MEL --> VOC["Neural Vocoder (HiFi-GAN / VITS)"]
    VOC --> PCM["Audio Waveform 16kHz PCM16"]
```

### 4. Konversi Sinyal Elektro-Akustik Lengkap (11 Tahap)
```mermaid
flowchart LR
    V["1. Human Voice"] --> AP["2. Acoustic Pressure p(r,t)"]
    AP --> MIC["3. Microphone Transduction"]
    MIC --> ES["4. Electrical Signal v(t)"]
    ES --> ADC["5. ADC (fs=16kHz, B=16bit)"]
    ADC --> DSP["6. DSP (STFT / Mel, Tanpa Denoise)"]
    DSP --> NN["7. Neural Speech (ASR + NTP/MTP + TTS)"]
    NN --> DAC["8. DAC Reconstruction"]
    DAC --> AMP["9. Power Amplifier"]
    AMP --> SPK["10. Electromagnetic Loudspeaker"]
    SPK --> OUT["11. Acoustic Pressure Output"]
```

### 5. Transduksi Elektromagnetik Mikrofon & Loudspeaker
```mermaid
flowchart TD
    subgraph MIC_DYN["Mikrofon Dinamis (Hukum Faraday)"]
        P_IN["Gelombang Tekanan p(t)"] --> DIA1["Diafragma + Kumparan Bergerak"]
        DIA1 --> FLUX["Perubahan Fluks Magnet dPhi_B/dt"]
        FLUX --> EMF["Tegangan Induksi eps = -N dPhi_B/dt"]
    end
    subgraph SPK_LOR["Loudspeaker (Gaya Lorentz)"]
        CURR["Arus Audio I(t)"] --> COIL["Voice Coil di Medan Magnet B"]
        COIL --> LOR["Gaya Lorentz F = B I L sin(theta)"]
        LOR --> CONE["Osilator Teredam m x'' + b x' + k x = F(t)"]
    end
```

### 6. Mesin Status Interaksi Full-Duplex Real-Time
```mermaid
stateDiagram-v2
    [*] --> LISTENING
    LISTENING --> THINKING: VAD speech_start + Partial ASR
    THINKING --> SPEAKING: First TTS Streaming Chunk (TTFA ~295ms)
    SPEAKING --> INTERRUPTION: AEC-Cleaned VAD Detects User Barge-In
    INTERRUPTION --> RECOVERY: Flush Playback Buffer (<=40ms) + Context Rollback
    RECOVERY --> LISTENING: Ready for Overlapping Turn
    SPEAKING --> LISTENING: Utterance Complete
```

### 7. Pipeline Pelatihan Model (NTP, MTP, Quantization, & Alignment)
```mermaid
flowchart TD
    DATA["Korpus Multi-Sektor + Manifest Audio"] --> PRE["Pre-train Looped Transformer (RoPE + MoE + JEPA + REPA)"]
    PRE --> LAB["Split 3 + 3 Metode Labelling + Fitting/Upper-Fitting"]
    LAB --> MID["Mid-Training Domain + 25% Replay Buffer"]
    MID --> DUAL["Dual Objective: NTP (Human Agent Chatbot) + MTP K=4 (8 Sektor & Dataset)"]
    DUAL --> ALIGN["Safety Guardrail (UU PDP) + DPO + RLHF"]
    ALIGN --> QUANT["Quantized Checkpoints: Q4_K_M, FP4+FP8 Mixed, NVFP4"]
```

### 8. Pipeline Evaluasi & Audit Zero-Duplication
```mermaid
flowchart LR
    M["Model & Checkpoint"] --> E_ASR["ASR: WER, CER (Whisper & NVIDIA Omni)"]
    M --> E_LM["LM: NTP Loss, PPL, MTP Horizon L1..L4"]
    M --> E_Q["Quant: SNR dB, Compression, Sector Retention %"]
    E_ASR --> AUD["Global SHA-256 Audit (0 Duplikat GitHub & Drive)"]
    E_LM --> AUD
    E_Q --> AUD
    AUD --> PUB["Sinkronisasi Canonical: GitHub + Vercel Storage + Drive"]
```

---

## B. Skema Terpadu & Analisis Matematis Dataset (Bagian 2)

Skema manifest terpadu (`audio_unified_manifest.{csv,xlsx,jsonl}`) menyimpan seluruh bidang standar (`id`, `text`, `language`, `speaker_id`, `audio_filepath`, `sample_rate`, `channels`, `bit_depth`, `duration`, `source`, `split`) ditambah metadata sektoral, QC, dan provenance (`sector`, `context`, `status_sintetis`, `denoise_applied`, `dataset_origin`, `sha256`).

### Rumus Penyimpanan & Analisis Dimensi
$$D = \frac{f_s \cdot C \cdot B \cdot T}{8}$$
- **Variabel**: $f_s$ [Hz = $\text{s}^{-1}$], $C$ [channel, tak berdimensi], $B$ [bit], $T$ [s].
- **Analisis Dimensi**: $[D] = (\text{s}^{-1})(1)(\text{bit})(\text{s}) / (\text{bit}/\text{byte}) = \text{byte}$.
- **Contoh Numerik Terukur** (`speech_dsp_physics_em.json`): Untuk `1` jam ($T=3600\text{ s}$) audio mono ($C=1$) 16-bit ($B=16$):
  - $f_s = 16000\text{ Hz} \Rightarrow D = (16000 \times 1 \times 16 \times 3600)/8 = 115.200.000\text{ byte} \approx 109,86\text{ MB/jam}$.
  - Perbandingan: $8\text{ kHz} \to 54,93\text{ MB/jam}$; $44,1\text{ kHz} \to 302,81\text{ MB/jam}$; $48\text{ kHz} \to 329,59\text{ MB/jam}$.
- **Distribusi & Pembobotan**: $P(\text{lang}_i) = N_i / N_{\text{total}}$, $P(\text{speaker}_j) = N_j / N_{\text{total}}$, dan loss berbobot $L_{\text{dataset}} = \sum_i w_i L_i$ dengan bobot invers proporsional $w_i = N_{\text{total}} / (K \cdot N_i)$ untuk menyeimbangkan rekaman manusia asli vs TTS sintetis. Teks saja **tidak** dihitung sebagai sampel ASR asli sebelum dikonversi/dipasangkan dengan audio yang lolos QC Worker.

---

## C. Formulasi Matematis Inti, Derivasi, & Contoh Numerik Terverifikasi

Seluruh rumus berikut telah diimplementasikan dan diverifikasi secara numerik dalam `speech_dsp_physics_em.py`, `ntp_mtp_experiments.py`, `quantized_checkpoints.py`, dan `pipeline.py`.

### 1. Text-to-Speech (TTS) Objectives (Bagian 3)
- **Mel Spectrogram Loss**: $L_{\text{mel}} = \frac{1}{TF}\sum_{t=1}^T \sum_{f=1}^F |M_{\text{pred}}(t,f) - M_{\text{target}}(t,f)|$. Nilai terukur pada pasangan sampel FLEURS vs UMKM TTS (`n_fft=512`): $L_{\text{mel,log1p}} = 0,1397$.
- **Multi-Resolution STFT Loss**: $L_{\text{STFT}} = \sum_{r} (L_{\text{sc},r} + \lambda_r L_{\log,r})$ dengan $L_{\text{sc}} = \frac{\|S_{\text{pred}} - S_{\text{target}}\|_F}{\|S_{\text{target}}\|_F + \varepsilon}$ dan $L_{\log} = \|\log(|S_{\text{pred}}|+\varepsilon) - \log(|S_{\text{target}}|+\varepsilon)\|_1$. Hasil terukur melintasi 3 resolusi (`256/64`, `512/128`, `1024/256`): total $L_{\text{STFT}} = 30,2155$.
- **Duration & Pitch ($F_0$)**: $L_{\text{duration}} = \|\hat{d}-d\|_1$, $L_{\text{pitch}} = \|\hat{F}_0 - F_0\|_1$.
- **Least-Squares GAN Vocoder**: $L_D = \mathbb{E}[(D(x)-1)^2] + \mathbb{E}[D(G(z))^2]$, $L_{G,\text{adv}} = \mathbb{E}[(D(G(z))-1)^2]$; contoh $D(x)=0,88, D(G(z))=0,18 \Rightarrow L_D = 0,0468, L_{G,\text{adv}} = 0,6724$.
- **Objektif Gabungan**: $L_{\text{TTS}} = \lambda_1 L_{\text{mel}} + \lambda_2 L_{\text{STFT}} + \lambda_3 L_{\text{duration}} + \lambda_4 L_{\text{pitch}} + \lambda_5 L_{G,\text{adv}} + \lambda_6 L_{\text{feature}}$.

### 2. Automatic Speech Recognition (ASR) Objectives (Bagian 4)
- **CTC**: $L_{\text{CTC}} = -\log \sum_{\pi \in \mathcal{B}^{-1}(y)} P(\pi \mid x)$. Contoh numerik 3 frame untuk target `"ab"` (jalur valid `"aab"`, `"a-b"`, `"-ab"`): $P(\text{"ab"} \mid x) = 0,488 \Rightarrow L_{\text{CTC}} = 0,71744$.
- **Encoder-Decoder Attention**: $e_{ti} = \text{score}(s_t, h_i)$, $\alpha_{ti} = \frac{\exp(e_{ti})}{\sum_j \exp(e_{tj})}$, $c_t = \sum_i \alpha_{ti} h_i$. Untuk skor $[2,4;\ 0,8;\ -0,5;\ 1,1]$ diperoleh $\alpha = [0,6538;\ 0,1320;\ 0,0360;\ 0,1782]$ ($\sum \alpha = 1,0$).
- **RNN-T Joint Network**: $h_t = \text{Encoder}(x)_t$, $g_u = \text{Prediction}(y_{<u})$, $z_{t,u} = \text{JointNetwork}(h_t, g_u)$, $P(k \mid t,u) = \text{softmax}(z_{t,u})_k$, $L_{\text{RNNT}} = -\log \sum_{a \in \mathcal{A}(y)} \prod P(a_{t,u}\mid t,u)$.
- **Metrik**: $\text{WER} = (S + D + I)/N$, $\text{CER} = (S_c + D_c + I_c)/N_c$. Terukur pada 18 klip audio tanpa denoise dengan `openai-whisper tiny`: **WER = 0,4179**, **CER = 0,1840**.

### 3. Next-Token Prediction (NTP) vs Multi-Token Prediction (MTP) (Bagian 5)
- **NTP**: $P(y_1,\dots,y_T) = \prod_t P(y_t \mid y_{<t})$, $L_{\text{NTP}} = -\sum_t \log P_\theta(y_t \mid y_{<t})$.
- **MTP**: $L_{\text{MTP}} = \sum_{k=1}^K \lambda_k L_k$ dengan $L_k = -\sum_t \log P_\theta(y_{t+k} \mid y_{\le t})$.
- **Perbedaan dari Speculative Decoding**: MTP mengubah *objektif pelatihan* (multi-head future loss) agar representasi tersembunyi mengantisipasi konteks horizon panjang; speculative decoding adalah teknik *inferensi* draft-and-verify tanpa mengubah distribusi probabilitas target.
- **Hasil Eksperimen Terukur (`ntp_mtp_experiments.py`, `L=96, K=4`)**:
  - `NTP_Only_Baseline`: Valid NTP Loss `1,5303` (PPL `4,62`), 8-sektor Acc `0,4343`, Chatbot 14-sektor Acc `0,1429`.
  - `NTP+MTP_K4`: Valid NTP Loss `1,4868` (PPL `4,42`), Horizon losses $[1,4868;\ 2,0256;\ 2,2751;\ 2,3721]$, 8-sektor Acc `0,3943`, Chatbot 14-sektor Acc `0,2143`. Ini membuktikan bahwa MTP membantu menurunkan perplexity NTP & memperbaiki routing chatbot 14-sektor namun tidak otomatis menang di semua metrik hilir tanpa tuning kapasitas/epoch.

### 4. Fisika Akustik & Propagasi Gelombang (Bagian 6)
- **Persamaan Gelombang**: $\nabla^2 p(\mathbf{r},t) - \frac{1}{c^2}\frac{\partial^2 p(\mathbf{r},t)}{\partial t^2} = 0$, solusi 1D $p(x,t) = p_0 + \Delta p_{\max}\cos(kx - \omega t + \phi)$ dengan $k = 2\pi/\lambda$, $\omega = 2\pi f$, $c = f\lambda$.
  - Cek dimensi: $[f\lambda] = \text{s}^{-1}\cdot \text{m} = \text{m/s} = [c]$.
  - Panjang gelombang pada $c=343\text{ m/s}$: $100\text{ Hz} \to 3,43\text{ m}$; $250\text{ Hz} \to 1,372\text{ m}$; $500\text{ Hz} \to 0,686\text{ m}$; $1000\text{ Hz} \to 0,343\text{ m}$; $2000\text{ Hz} \to 0,1715\text{ m}$; $4000\text{ Hz} \to 0,0858\text{ m}$; $8000\text{ Hz} \to 0,0429\text{ m}$.
- **Kecepatan Bunyi & Suhu**: $c = \sqrt{\gamma R T / M}$ ($\gamma=1,4$, $R=8,31446\text{ J/(mol}\cdot\text{K)}$, $M=0,028964\text{ kg/mol}$): $0^\circ\text{C} \to 331,32\text{ m/s}$; $20^\circ\text{C} \to 343,24\text{ m/s}$; $35^\circ\text{C} \to 351,91\text{ m/s}$.
- **Tekanan, Intensitas, SPL**: $I = p_{\text{rms}}^2 / (\rho c)$ [$\text{W/m}^2$], $\text{SPL} = 20\log_{10}(p_{\text{rms}}/20\,\mu\text{Pa})$ [dB]: $p_{\text{rms}}=0,02\text{ Pa} \to I = 9,686\times 10^{-7}\text{ W/m}^2$, $\text{SPL} = 60,0\text{ dB}$; $p_{\text{rms}}=2,0\text{ Pa} \to \text{SPL} = 100,0\text{ dB}$.
- **Pitch Fundamental & Harmonik**: $F_0 = 1/T_0$, $f_n = n F_0$ (perempuan $210\text{ Hz} \Rightarrow T_0=4,762\text{ ms}$; laki-laki $125\text{ Hz} \Rightarrow T_0=8,0\text{ ms}$).

### 5. Digital Signal Processing (DSP) (Bagian 7)
- **Nyquist-Shannon**: $f_s > 2 f_{\max}$. Dipilih **`16 kHz`** untuk ASR/TTS UMKM ($f_{\max}=8\text{ kHz}$ mencakup formants & frikatif ucapan manusia sambil menghemat memori $3\times$ vs $48\text{ kHz}$).
- **Kuantisasi $B$-bit**: $Q = 2^B$, $\Delta = 2/Q$, $P_q = \Delta^2/12$, $\text{SNR}_q \approx 6,02B + 1,76\text{ dB}$. Untuk 16-bit PCM: $Q=65.536$, $\text{SNR}_q = 98,09\text{ dB}$ (terverifikasi eksak terhadap rumus).
- **STFT & Resolusi**: $X(m,k) = \sum_{n=0}^{N-1} x[n+mH] w[n] e^{-j2\pi kn/N}$, $\Delta f = f_s/N$, $\Delta t = H/f_s$ (pada $f_s=16\text{ kHz}$: `N=512, H=128` $\Rightarrow \Delta f = 31,25\text{ Hz}, \Delta t = 8,0\text{ ms}$).
- **Skala Mel**: $\text{Mel}(f) = 2595\log_{10}(1 + f/700)$ dan invers $f = 700(10^{\text{Mel}/2595}-1)$ (roundtrip error $<10^{-6}\text{ Hz}$).
- **Resampling Rasional**: $48\text{ kHz} \to 16\text{ kHz}$ berasio $L/M = 1/3$; $44,1\text{ kHz} \to 16\text{ kHz}$ berasio $160/441$ disertai low-pass anti-aliasing sebelum desimasi.

### 6. Elektromagnetisme & Transduser Audio (Bagian 8)
- **Persamaan Maxwell**: $\nabla\cdot\mathbf{E} = \rho_e/\varepsilon_0$, $\nabla\cdot\mathbf{B} = 0$, $\nabla\times\mathbf{E} = -\partial\mathbf{B}/\partial t$, $\nabla\times\mathbf{B} = \mu_0\mathbf{J} + \mu_0\varepsilon_0\partial\mathbf{E}/\partial t$.
- **Mikrofon Dinamis (Faraday)**: $\varepsilon = -N d\Phi_B/dt$ ($\Phi_B = \int \mathbf{B}\cdot d\mathbf{A}$). Contoh ($B=0,8\text{ T}, N=150, d=25\text{ mm}, l=11,781\text{ m}, v_{\text{peak}}=0,04\text{ m/s}$) $\Rightarrow \varepsilon_{\text{peak}} = 376,991\text{ mV}$.
- **Loudspeaker (Lorentz)**: $F = B I L \sin\theta$. Contoh ($B=1,1\text{ T}, I=1,5\text{ A}, L=8,5\text{ m}, \theta=90^\circ$) $\Rightarrow F = 14,025\text{ N}$.
- **Mikrofon Kondensor**: $C = \varepsilon A/d$, $i = dQ/dt = V_{\text{bias}} dC/dt$ ($A=1,5\times 10^{-4}\text{ m}^2, d_0=20\,\mu\text{m}, V=48\text{ V}$) $\Rightarrow C_0 = 66,406\text{ pF}, i_{\text{peak}} = 100,139\text{ nA}$.
- **Osilator Diafragma Mekanis**: $m\ddot{x} + b\dot{x} + kx = F(t)$, $\omega_0 = \sqrt{k/m}$, $f_0 = \omega_0/(2\pi)$, $\zeta = b/(2\sqrt{mk})$. Contoh ($m=12\text{ g}, k=1800\text{ N/m}, b=1,8\text{ N}\cdot\text{s/m}$) $\Rightarrow f_0 = 61,64\text{ Hz}$, $\zeta = 0,1936$ (*underdamped*), simpangan tunak $0,5556\text{ mm}$, puncak transien $0,8530\text{ mm}$.

### 7. Arsitektur Full-Duplex, Optimasi, & Kualitas Suara (Bagian 9–11)
- **Latensi & RTF**: $T_{\text{total}} = T_{\text{capture}} + T_{\text{buffer}} + T_{\text{preprocess}} + T_{\text{inference}} + T_{\text{transport}} + T_{\text{playback}}$ dan $\text{RTF} = T_{\text{proc}}/T_{\text{audio}}$. Simulasi buffer `10..160 ms` memperlihatkan trade-off latensi ujung-ke-ujung `165,0 → 315,0 ms` vs step-RTF `10,3 → 0,644`.
- **Adam Optimizer**: Koreksi bias $m_t, v_t \to \hat{m}_t, \hat{v}_t$ diverifikasi 1 langkah ($\theta_0=1,25 \to \theta_1=1,24$).
- **Kualitas Suara**: `CosSim(a,b)` tidak menggantikan uji pendengar manusia (MOS $= \frac{1}{N}\sum s_i$ dengan interval kepercayaan).

---

## D. Estimasi Kebutuhan Komputasi & GPU vs Mesin Lokal (Bagian F & 14)
- **Mesin Lokal Saat Ini**: Intel i5-6300U (2-core), 7,7 GB RAM, tanpa GPU — hanya layak untuk kurasi dataset, DSP/fisika, eksperimen NTP/MTP mini (`d=64`, `107.921` param), kuantisasi pasca-latih, dan evaluasi `whisper-tiny` CPU.
- **Estimasi GPU Produksi (untuk Model Penuh)**:
  - Fine-tuning Whisper-large-v3 / Conformer RNN-T (Indonesia 100+ jam): 1x–2x GPU VRAM 24 GB (FP16/BF16, batch 16).
  - Pelatihan VITS / FastPitch + HiFi-GAN TTS (Bahasa Indonesia): 1x GPU VRAM 16–24 GB.
  - LLM Chatbot Sektoral 8B–30B dengan checkpoint **`NVFP4` / `FP4+FP8 Mixed` / `Q4_K_M`**: ~6–18 GB VRAM saat inferensi (Blackwell/Hopper Tensor Core untuk NVFP4/FP8; CPU/GPU via `llama.cpp` untuk `Q4_K_M`).

---

## E. Peta 12 Fase Riset (Bagian 14)
| Fase | Fokus | Status Implementasi di Repo |
|---|---|---|
| 1–2 | Ingesti, Normalisasi, Manifest & QC Worker | Selesai (`ekspor.py`, `audio_qc_and_dedup.py`) |
| 3 | Generasi Suara Sintetis (No Denoise, Berlabel `SINTETIS`) | Selesai (`audio_wav_qc/` via `edge-tts`) |
| 4–5 | Baseline ASR (`whisper-tiny` + Omni) & Formulasi Loss TTS | Selesai (`audio_pipeline.py`, `speech_dsp_physics_em.py`) |
| 6 | Eksperimen NTP vs MTP (`K=4`) & Looped Transformer | Selesai (`ntp_mtp_experiments.py`, `pipeline.py`) |
| 7–8 | Validasi DSP, Fisika Akustik & Elektromagnetik Transduser | Selesai (`speech_dsp_physics_em.py`) |
| 9–10 | Streaming Buffer Trade-offs & State Machine Full-Duplex | Selesai (simulasi terstruktur di `speech_dsp_physics_em.py`) |
| 11–12 | Kuantisasi (`Q4_K_M`, `FP4+FP8`, `NVFP4`), Dedup Audit, Publikasi | Selesai (`quantized_checkpoints.py`, `audit_dedup.py`) |
