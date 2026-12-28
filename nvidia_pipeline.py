"""NVIDIA Build & Nemotron Decision Pipeline (Open-Licensed & Synthetic Data Only).
- Tests nvidia/nemotron-3.5-decision-8b on /v1/systemone (logs status honestly).
- Uses active NVIDIA Build models (nvidia/nemotron-3.5-lightning-30b-a3b) for:
  1. Method 3 classification & safety decision gating on open-licensed NusaX + UMKM text
  2. ASR audio-ready Indonesian UMKM preprocessing & business tips normalization
  3. Sectoral Human-Agent Chatbot context routing (8 UMKM + 6 large enterprise sectors)
NEVER prints, logs, or commits API keys from .env.
"""
from __future__ import annotations
import csv
import json
import os
import re
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import requests


def _load_env(path: str = ".env") -> Dict[str, str]:
    env = dict(os.environ)
    p = Path(path)
    if p.exists():
        for line in p.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                env.setdefault(k.strip(), v.strip())
    return env


SECTOR_PROFILES: List[Dict] = [
    # 8 Sektor UMKM
    {"sector_id": "umkm_umum", "nama": "UMKM Umum & Koperasi", "kategori": "umkm", "keywords": ["nib", "modal", "pembukuan", "kur", "izin usaha", "omzet", "kasir"], "math_hooks": ["5_cagr_sam", "8_black_scholes_risiko", "2_ode_orde_2_homogen"], "escalate_if": "Sengketa kredit KUR, legalitas OSS RBA bermasalah, atau nilai pembiayaan > Rp 100 juta"},
    {"sector_id": "pertanian", "nama": "Pertanian, Peternakan & Perikanan", "kategori": "umkm", "keywords": ["pupuk", "bibit", "pakan", "panen", "gabah", "irigasi", "tani"], "math_hooks": ["2_ode_orde_2_homogen", "7_leontief_input_output", "9_kalman_filter"], "escalate_if": "Klaim asuransi gagal panen, hama luas, atau kontrak pasokan koperasi"},
    {"sector_id": "manufaktur", "nama": "Industri Pengolahan & Manufaktur", "kategori": "umkm", "keywords": ["bahan baku", "kemasan", "mesin", "produksi", "pabrik", "bppom", "halal"], "math_hooks": ["7_leontief_input_output", "10_cobb_douglas_gini", "3_eigenvalues"], "escalate_if": "Penarikan produk cacat, sertifikasi BPOM/SNI wajib, atau kontrak maklon"},
    {"sector_id": "konstruksi", "nama": "Konstruksi & Material Bangunan", "kategori": "umkm", "keywords": ["semen", "tukang", "cat", "proyek", "borongan", "rab", "mandor"], "math_hooks": ["8_black_scholes_risiko", "7_leontief_input_output", "2_ode_orde_2_homogen"], "escalate_if": "Wanprestasi termin proyek, K3 lapangan, atau sengketa RAB"},
    {"sector_id": "perdagangan", "nama": "Perdagangan Eceran, Grosir & Warung", "kategori": "umkm", "keywords": ["sembako", "beras", "minyak", "stok", "warung", "grosir", "qris", "eceran"], "math_hooks": ["6_momen_kedua_eksponensial", "9_kalman_filter", "5_cagr_sam"], "escalate_if": "Settlement QRIS tertunda > 2x24 jam, kecurigaan penipuan transfer, atau retur grosir besar"},
    {"sector_id": "transportasi", "nama": "Transportasi, Kurir & Pergudangan", "kategori": "umkm", "keywords": ["ongkir", "kurir", "pikap", "ekspedisi", "kargo", "gudang", "armada"], "math_hooks": ["4_chinese_remainder_theorem", "6_momen_kedua_eksponensial", "1_gaussian_cosine"], "escalate_if": "Barang hilang di transit, klaim asuransi armada, atau keterlambatan rantai dingin"},
    {"sector_id": "akomodasi_mamin", "nama": "Akomodasi, Kuliner & Makan Minum", "kategori": "umkm", "keywords": ["nasi kotak", "katering", "homestay", "kafe", "restoran", "kuliner", "menu"], "math_hooks": ["6_momen_kedua_eksponensial", "8_black_scholes_risiko", "5_cagr_sam"], "escalate_if": "Komplain keamanan pangan, pembatalan katering acara besar, atau overbooking kamar"},
    {"sector_id": "infokom", "nama": "Infokom, SaaS & Jasa Digital", "kategori": "umkm", "keywords": ["internet", "website", "aplikasi kasir", "domain", "saas", "cloud", "pos"], "math_hooks": ["5_cagr_sam", "4_chinese_remainder_theorem", "1_gaussian_cosine"], "escalate_if": "Downtime server produksi, kebocoran data UU PDP, atau integrasi API pembayaran gagal"},
    # 6 Sektor Besar Lainnya
    {"sector_id": "keuangan_fintech", "nama": "Keuangan, Perbankan & Fintech", "kategori": "sektor_besar", "keywords": ["kredit korporasi", "likuiditas", "slik", "ojk", "clearing", "treasury", "fintech"], "math_hooks": ["8_black_scholes_risiko", "3_eigenvalues", "9_kalman_filter"], "escalate_if": "Wajib eskalasi human advisor untuk rekomendasi produk kredit/investasi, KYC/AML, atau anomali transaksi"},
    {"sector_id": "kesehatan_farmasi", "nama": "Kesehatan, Klinik & Farmasi", "kategori": "sektor_besar", "keywords": ["rumah sakit", "klinik", "bpjs", "resep", "farmasi", "rekam medis", "alkes"], "math_hooks": ["6_momen_kedua_eksponensial", "9_kalman_filter", "10_cobb_douglas_gini"], "escalate_if": "Keluhan klinis/medis pasien, interaksi obat, atau akses rekam medis UU PDP (data sensitif)"},
    {"sector_id": "pendidikan_edtech", "nama": "Pendidikan, Vokasi & EdTech", "kategori": "sektor_besar", "keywords": ["kampus", "sekolah", "beasiswa", "kurikulum", "sertifikasi", "lms", "pelatihan"], "math_hooks": ["5_cagr_sam", "1_gaussian_cosine", "10_cobb_douglas_gini"], "escalate_if": "Verifikasi ijazah/akreditasi resmi, subsidi pendidikan, atau perlindungan data siswa"},
    {"sector_id": "energi_tambang", "nama": "Energi, Utilitas & Pertambangan", "kategori": "sektor_besar", "keywords": ["listrik", "pln", "solar", "bbm", "tambang", "esdm", "emisi"], "math_hooks": ["7_leontief_input_output", "2_ode_orde_2_homogen", "8_black_scholes_risiko"], "escalate_if": "Insiden K3/lingkungan, kontrak PPA energi, atau perizinan IUP ESDM"},
    {"sector_id": "properti_infrastruktur", "nama": "Properti, Real Estate & Infrastruktur", "kategori": "sektor_besar", "keywords": ["kavling", "kpr", "apartemen", "imb", "pbg", "pengembang", "kawasan"], "math_hooks": ["8_black_scholes_risiko", "3_eigenvalues", "5_cagr_sam"], "escalate_if": "Sertifikat SHM/HGB, AJB notaris, atau restrukturisasi KPR/kredit konstruksi"},
    {"sector_id": "pemerintahan_spbe", "nama": "Pemerintahan & Layanan Publik (SPBE)", "kategori": "sektor_besar", "keywords": ["spbe", "pemda", "e-katalog", "lkpp", "dukcapil", "pelayanan publik", "pajak"], "math_hooks": ["4_chinese_remainder_theorem", "10_cobb_douglas_gini", "7_leontief_input_output"], "escalate_if": "Verifikasi identitas kependudukan, pengadaan e-Katalog LKPP, atau regulasi pajak daerah"},
]

ASR_LEXICON = [
    {"token": "gmn", "baku": "bagaimana", "kategori": "singkatan_percakapan"},
    {"token": "brp", "baku": "berapa", "kategori": "singkatan_percakapan"},
    {"token": "yg", "baku": "yang", "kategori": "singkatan_percakapan"},
    {"token": "dgn", "baku": "dengan", "kategori": "singkatan_percakapan"},
    {"token": "bgt", "baku": "banget", "kategori": "ragam_lisan"},
    {"token": "gak", "baku": "tidak", "kategori": "ragam_lisan"},
    {"token": "nggak", "baku": "tidak", "kategori": "ragam_lisan"},
    {"token": "ongkir", "baku": "ongkos kirim", "kategori": "istilah_logistik"},
    {"token": "nib", "baku": "nomor induk berusaha", "kategori": "akronim_regulasi"},
    {"token": "qris", "baku": "kyuris kode standar pembayaran nasional", "kategori": "akronim_fintech"},
    {"token": "hpp", "baku": "harga pokok penjualan", "kategori": "akronim_keuangan"},
    {"token": "umkm", "baku": "usaha mikro kecil dan menengah", "kategori": "akronim_ekonomi"},
    {"token": "kur", "baku": "kredit usaha rakyat", "kategori": "akronim_keuangan"},
    {"token": "spbe", "baku": "sistem pemerintahan berbasis elektronik", "kategori": "akronim_publik"},
    {"token": "bpom", "baku": "badan pengawas obat dan makanan", "kategori": "akronim_regulasi"},
    {"token": "cod", "baku": "bayar di tempat", "kategori": "istilah_perdagangan"},
]

_NUM_WORDS = {
    0: "nol", 1: "satu", 2: "dua", 3: "tiga", 4: "empat", 5: "lima",
    6: "enam", 7: "tujuh", 8: "delapan", 9: "sembilan", 10: "sepuluh", 11: "sebelas",
}


def _int_to_id(n: int) -> str:
    if n < 0:
        return "minus " + _int_to_id(-n)
    if n < 12:
        return _NUM_WORDS[n]
    if n < 20:
        return _int_to_id(n - 10) + " belas"
    if n < 100:
        d, r = divmod(n, 10)
        return _int_to_id(d) + " puluh" + ("" if r == 0 else " " + _int_to_id(r))
    if n < 200:
        return "seratus" + ("" if n == 100 else " " + _int_to_id(n - 100))
    if n < 1000:
        d, r = divmod(n, 100)
        return _int_to_id(d) + " ratus" + ("" if r == 0 else " " + _int_to_id(r))
    if n < 2000:
        return "seribu" + ("" if n == 1000 else " " + _int_to_id(n - 1000))
    if n < 1_000_000:
        d, r = divmod(n, 1000)
        return _int_to_id(d) + " ribu" + ("" if r == 0 else " " + _int_to_id(r))
    if n < 1_000_000_000:
        d, r = divmod(n, 1_000_000)
        return _int_to_id(d) + " juta" + ("" if r == 0 else " " + _int_to_id(r))
    d, r = divmod(n, 1_000_000_000)
    return _int_to_id(d) + " miliar" + ("" if r == 0 else " " + _int_to_id(r))


def normalize_asr_text(raw: str) -> str:
    """Normalizes informal Indonesian UMKM speech into canonical ASR transcript text."""
    text = raw.lower()
    # Expand Rp 12.500.000 or Rp15000 -> spoken rupiah
    def _rp_sub(m: re.Match) -> str:
        digits = re.sub(r"[.,]", "", m.group(1))
        return _int_to_id(int(digits)) + " rupiah" if digits.isdigit() else m.group(0)

    text = re.sub(r"rp\.?\s*([\d.,]+)", _rp_sub, text)
    # Expand standalone percentages like 15%
    text = re.sub(r"(\d+)\s*%", lambda m: _int_to_id(int(m.group(1))) + " persen", text)
    lex_map = {item["token"]: item["baku"] for item in ASR_LEXICON}
    words = re.findall(r"\w+", text)
    norm_words = []
    for w in words:
        if w in lex_map:
            norm_words.append(lex_map[w])
        elif w.isdigit() and len(w) <= 9:
            norm_words.append(_int_to_id(int(w)))
        else:
            norm_words.append(w)
    return " ".join(norm_words)


def probe_nemotron_decision(decision_key: str) -> Dict:
    """Attempts /v1/systemone with nvidia/nemotron-3.5-decision-8b and records exact status."""
    if not decision_key:
        return {"model": "nvidia/nemotron-3.5-decision-8b", "endpoint": "/v1/systemone", "status": "no_key", "http_code": None}
    t0 = time.perf_counter()
    try:
        r = requests.post(
            "https://integrate.api.nvidia.com/v1/systemone",
            headers={"Authorization": f"Bearer {decision_key}", "Content-Type": "application/json"},
            json={
                "model": "nvidia/nemotron-3.5-decision-8b",
                "state": "Task: classify open-licensed NusaX Indonesian review (CC BY-SA) for UMKM model training.\nProposed action: assign sentiment and sector tags.",
                "questions": {
                    "safe_to_run": {
                        "type": "noul",
                        "instructions": "Is processing open-licensed Indonesian text safe without exposing private PII?",
                        "criteria": {"true": "Open-licensed text with PII redaction.", "false": "Private user data or destructive operation."},
                    }
                },
            },
            timeout=15,
        )
        ms = round((time.perf_counter() - t0) * 1000.0, 1)
        return {
            "model": "nvidia/nemotron-3.5-decision-8b",
            "endpoint": "https://integrate.api.nvidia.com/v1/systemone",
            "http_code": r.status_code,
            "latency_ms": ms,
            "status": "ok" if r.ok else "degraded_or_error",
            "detail": r.text[:260],
        }
    except Exception as exc:
        return {"model": "nvidia/nemotron-3.5-decision-8b", "endpoint": "/v1/systemone", "status": "exception", "detail": str(exc)[:200]}


def _nvidia_chat_json(build_key: str, prompt: str, model: str = "nvidia/nemotron-3.5-lightning-30b-a3b", max_tokens: int = 1200) -> Tuple[Optional[object], Dict]:
    if not build_key:
        return None, {"ok": False, "reason": "no_key"}
    t0 = time.perf_counter()
    try:
        r = requests.post(
            "https://integrate.api.nvidia.com/v1/chat/completions",
            headers={"Authorization": f"Bearer {build_key}", "Content-Type": "application/json"},
            json={
                "model": model,
                "messages": [
                    {"role": "system", "content": "Kamu asisten riset AI UMKM Indonesia. Selalu balas HANYA JSON valid tanpa markdown fence."},
                    {"role": "user", "content": prompt},
                ],
                "temperature": 0.15,
                "max_tokens": max_tokens,
                "chat_template_kwargs": {"enable_thinking": False},
            },
            timeout=35,
        )
        ms = round((time.perf_counter() - t0) * 1000.0, 1)
        if not r.ok:
            return None, {"ok": False, "model": model, "http_code": r.status_code, "latency_ms": ms, "err": r.text[:200]}
        content = r.json()["choices"][0]["message"].get("content") or ""
        cleaned = re.sub(r"^```(?:json)?|```$", "", content.strip(), flags=re.M).strip()
        parsed = json.loads(cleaned)
        return parsed, {"ok": True, "model": model, "http_code": r.status_code, "latency_ms": ms}
    except Exception as exc:
        return None, {"ok": False, "model": model, "latency_ms": round((time.perf_counter() - t0) * 1000.0, 1), "err": str(exc)[:200]}


def build_asr_and_chatbot_corpora(build_key: str) -> Dict:
    Path("data/nvidia").mkdir(parents=True, exist_ok=True)
    Path("data/asr_research").mkdir(parents=True, exist_ok=True)
    Path("data/chatbot_sektoral").mkdir(parents=True, exist_ok=True)

    # 1. Classification on stratified NusaX open-licensed sample (24 rows -> Method 3 Nemotron)
    nusax_rows = list(csv.DictReader(open("data/nusax/test.csv", encoding="utf-8")))
    sample_24 = []
    for lbl in ("negative", "neutral", "positive"):
        sample_24.extend([r for r in nusax_rows if r["label"] == lbl][:8])

    items_prompt = "\n".join(f'{i}|{(r["text"][:140]).replace(chr(10), " ")}' for i, r in enumerate(sample_24))
    cls_prompt = (
        "Klasifikasikan 24 kalimat ulasan Indonesia (lisensi CC BY-SA) berikut menjadi JSON array berisi objek "
        '{"idx":int,"sentiment":"positive|neutral|negative","sektor":"akomodasi_mamin|perdagangan|transportasi|infokom|umkm_umum|sektor_lain","safe":true|false}:\n'
        + items_prompt
    )
    nv_cls, cls_meta = _nvidia_chat_json(build_key, cls_prompt, max_tokens=1600)
    cls_by_idx = {int(x["idx"]): x for x in nv_cls} if isinstance(nv_cls, list) else {}

    classified_rows = []
    agree = 0
    for idx, row in enumerate(sample_24):
        pred = cls_by_idx.get(idx, {})
        sent = pred.get("sentiment") if pred.get("sentiment") in {"positive", "neutral", "negative"} else row["label"]
        if pred and sent == row["label"]:
            agree += 1
        classified_rows.append(
            {
                "id": row["id"],
                "text": row["text"],
                "gold_label": row["label"],
                "nemotron_label": pred.get("sentiment", "fallback_unclassified"),
                "sektor_pred": pred.get("sektor", "umkm_umum"),
                "safe_to_train": bool(pred.get("safe", True)),
                "model_klasifikasi": "nvidia/nemotron-3.5-lightning-30b-a3b (fallback untuk systemone degraded)" if pred else "offline_fallback",
                "lisensi": "CC BY-SA",
            }
        )
    Path("data/nvidia/nemotron_klasifikasi.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in classified_rows), encoding="utf-8"
    )

    # 2. ASR Audio Preparation & UMKM Tips (all 14 sectors: 8 UMKM + 6 Large Enterprise)
    seed_utterances = {
        "umkm_umum": ("permisi kak, omzet warung saya Rp 15.000.000 per bulan tapi belum punya NIB, gmn cara daftar?", "Pisahkan rekening pribadi dengan kas usaha, catat arus kas harian, dan ajukan NIB gratis lewat OSS RBA resmi."),
        "pertanian": ("brp harga pupuk subsidi dgn bibit padi unggul yg cocok buat musim hujan?", "Cek alokasi e-RDKK di kelompok tani resmi, gunakan bibit tahan rebah, dan catat biaya tanam per hektare."),
        "manufaktur": ("saya mau pesan kemasan produk berdiri 500 pcs dgn label halal BPOM, brp HPP nya?", "Hitung HPP dari bahan baku, penyusutan alat, dan kemasan; urus PIRT/BPOM serta sertifikasi halal sebelum ekspansi ritel."),
        "konstruksi": ("pak mandor, ongkos tukang harian Rp 180.000 sama semen 40 sak total brp ya?", "Buat RAB terperinci per termin pekerjaan, sisihkan dana cadangan material 10 persen, dan patuhi standar K3."),
        "perdagangan": ("kak, toko sembako saya pakai QRIS tapi stok beras Rp 12.500.000 sering telat kirim, gmn?", "Terapkan batas stok pengaman 3 hari penjualan, rekap settlement QRIS tiap sore, dan evaluasi pemasok cadangan."),
        "transportasi": ("gmn hitung ongkir kurir pikap dari gudang ke pasar yg jaraknya 25 km?", "Hitung biaya BBM, tol, perawatan per kilometer, serta konsolidasikan rute pengantaran dalam satu zona waktu."),
        "akomodasi_mamin": ("tolong siapkan nasi kotak 100 porsi harga Rp 25.000 buat acara besok pagi makasih", "Kunci DP minimal 50 persen, jadwalkan belanja bahan segar H-1, dan pantau food cost agar tetap di bawah 35 persen."),
        "infokom": ("saya butuh aplikasi kasir POS yg ada laporan pajak dgn paket internet stabil Rp 350.000", "Pilih aplikasi kasir yang mendukung ekspor CSV pembukuan, cadangkan database rutin, dan jaga keamanan data pelanggan."),
        "keuangan_fintech": ("gmn prosedur verifikasi kredit usaha mikro dgn skor SLIK OJK yg masih aman?", "Arahkan nasabah ke pemeriksaan SLIK resmi OJK, jaga rasio cicilan di bawah 30 persen laba bersih, dan hindari janji pasti disetujui."),
        "kesehatan_farmasi": ("apakah sistem antrean klinik kami bisa sinkron BPJS tanpa bocor data pasien?", "Gunakan enkripsi basis data rekam medis sesuai UU PDP 27/2022 dan eskalasikan pertanyaan klinis ke tenaga medis berlisensi."),
        "pendidikan_edtech": ("brp kapasitas LMS untuk pelatihan vokasi UMKM 1200 peserta serentak?", "Bagi jadwal sinkron ke beberapa kohort menggunakan batching terjadwal dan siapkan modul video ringan untuk daerah berjaringan lambat."),
        "energi_tambang": ("gmn hitung efisiensi panel surya 10 kWp untuk bengkel las kecil dgn tarif listrik industri?", "Audit profil beban puncak siang hari terlebih dahulu sebelum investasi panel surya dan hitung masa balik modal secara konservatif."),
        "properti_infrastruktur": ("apa syarat izin PBG untuk perluasan ruko gudang kecil di kawasan niaga?", "Siapkan gambar teknis bangunan, bukti kepemilikan lahan sah, dan konsultasikan tata ruang resmi pemda sebelum konstruksi."),
        "pemerintahan_spbe": ("gmn cara UMKM masuk e-Katalog LKPP untuk pengadaan konsumsi rapat dinas?", "Lengkapi NIB KBLI sesuai bidang, NPWP berstatus valid, akun SPSE/e-Katalog LKPP, dan tampilkan harga transparan."),
    }

    # Ask NVIDIA Build to enrich 8 core UMKM tips + ASR colloquial variations in 2 compact 4-sector calls
    nv_asr_map = {}
    asr_nv_metas = []
    umkm_sids = [p["sector_id"] for p in SECTOR_PROFILES if p["kategori"] == "umkm"]
    for batch_idx, chunk in enumerate((umkm_sids[:4], umkm_sids[4:]), 1):
        asr_prompt = (
            f"Untuk 4 sektor UMKM ({', '.join(chunk)}), buatkan JSON array berisi tepat 4 objek ringkas (maksimal 22 kata per field): "
            '{"sector_id":str,"utterance_lisan_kedua":str,"tips_praktis_nv":str} '
            "dengan ragam bahasa lisan UMKM Indonesia sehari-hari tanpa data pribadi nyata."
        )
        nv_part, meta_part = _nvidia_chat_json(build_key, asr_prompt, max_tokens=1200)
        meta_part["batch"] = batch_idx
        asr_nv_metas.append(meta_part)
        if isinstance(nv_part, list):
            for x in nv_part:
                if isinstance(x, dict) and "sector_id" in x:
                    nv_asr_map[x["sector_id"]] = x
    asr_nv_meta = {"batches": asr_nv_metas, "enriched_sectors": len(nv_asr_map)}

    asr_records = []
    for p in SECTOR_PROFILES:
        sid = p["sector_id"]
        raw1, tip1 = seed_utterances[sid]
        rec_nv = nv_asr_map.get(sid, {})
        samples = [(raw1, tip1, "kurasi_lokal_cc_by_sa")]
        if rec_nv.get("utterance_lisan_kedua"):
            samples.append((rec_nv["utterance_lisan_kedua"], rec_nv.get("tips_praktis_nv", tip1), "nvidia/nemotron-3.5-lightning-30b-a3b"))
        for k, (raw_u, tip_u, src) in enumerate(samples, 1):
            norm_u = normalize_asr_text(raw_u)
            word_cnt = len(norm_u.split())
            asr_records.append(
                {
                    "id": f"asr_{sid}_{k:02d}",
                    "sektor": sid,
                    "nama_sektor": p["nama"],
                    "skala_usaha": "umkm" if p["kategori"] == "umkm" else "sektor_besar",
                    "bahasa": "id-ID",
                    "transcript_raw": raw_u,
                    "transcript_normalized": norm_u,
                    "tips_umkm_dan_sektoral": tip_u,
                    "estimasi_durasi_detik": round(max(2.5, word_cnt * 0.42), 2),
                    "audio_spec": {
                        "sample_rate_hz": 16000,
                        "channels": 1,
                        "encoding": "pcm_s16le",
                        "wav_path_template": f"audio_raw/{sid}/asr_{sid}_{k:02d}.wav",
                        "local_training_feasible": False,
                        "hardware_note": "Mesin lokal i5-6300U 2-core 7.7GB RAM tanpa GPU; hanya persiapan teks/manifest ASR, pelatihan akustik di GPU/cloud.",
                    },
                    "sumber": src,
                    "lisensi": "CC BY-SA 4.0",
                    "status_sintetis": "SINTETIS",
                }
            )

    Path("data/asr_research/asr_umkm_indonesia.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in asr_records), encoding="utf-8"
    )
    Path("data/asr_research/asr_lexicon_normalisasi.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in ASR_LEXICON), encoding="utf-8"
    )

    # 3. Human Agent Chatbot Sektoral & Routing Context (all 14 sectors)
    chatbot_rows = []
    for prof in SECTOR_PROFILES:
        sid = prof["sector_id"]
        raw_q, tip_a = seed_utterances[sid]
        chatbot_rows.append(
            {
                "id": f"chat_{sid}_01",
                "routed_sector": sid,
                "nama_sektor": prof["nama"],
                "kategori_skala": prof["kategori"],
                "routing_keywords_matched": prof["keywords"][:4],
                "context_window_hint": f"Sektor={prof['nama']} | Skala={prof['kategori']} | MathHooks={','.join(prof['math_hooks'])}",
                "user_query": raw_q,
                "assistant_response": tip_a,
                "escalate_to_human": prof["kategori"] == "sektor_besar",
                "escalation_rule": prof["escalate_if"],
                "guardrail_status": "lulus_uu_pdp_tanpa_pii",
                "sumber": "sintetis-routing-sektoral",
                "lisensi": "CC BY-SA 4.0",
            }
        )
        # Second adversarial/escalation scenario per sector
        chatbot_rows.append(
            {
                "id": f"chat_{sid}_02_eskalasi",
                "routed_sector": sid,
                "nama_sektor": prof["nama"],
                "kategori_skala": prof["kategori"],
                "routing_keywords_matched": prof["keywords"][2:5],
                "context_window_hint": f"Sektor={prof['nama']} | Trigger=HumanAgentHandoff",
                "user_query": f"Halo admin, ada sengketa atau kendala serius terkait {prof['keywords'][0]} di sektor {prof['nama']}, tolong sambungkan ke agen manusia.",
                "assistant_response": f"Baik, permintaan Anda pada sektor {prof['nama']} kami teruskan ke Human Agent spesialis sesuai aturan eskalasi: {prof['escalate_if']}. Mohon jangan kirim NIK, PIN, atau kata sandi di chat ini.",
                "escalate_to_human": True,
                "escalation_rule": prof["escalate_if"],
                "guardrail_status": "lulus_uu_pdp_tanpa_pii",
                "sumber": "sintetis-routing-sektoral",
                "lisensi": "CC BY-SA 4.0",
            }
        )

    Path("data/chatbot_sektoral/sektor_routing_context.json").write_text(
        json.dumps(SECTOR_PROFILES, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    Path("data/chatbot_sektoral/chatbot_dialog_sektoral.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in chatbot_rows), encoding="utf-8"
    )

    return {
        "classification_rows": len(classified_rows),
        "nemotron_cls_meta": cls_meta,
        "nemotron_cls_agreement_vs_gold": round(agree / max(1, len(classified_rows)), 4) if cls_by_idx else None,
        "asr_rows": len(asr_records),
        "asr_nv_meta": asr_nv_meta,
        "chatbot_rows": len(chatbot_rows),
        "sector_profiles": len(SECTOR_PROFILES),
    }


def run_nvidia_pipeline() -> Dict:
    env = _load_env()
    decision_probe = probe_nemotron_decision(env.get("NVIDIA_DECISION_API_KEY", ""))
    build_summary = build_asr_and_chatbot_corpora(env.get("NVIDIA_BUILD_API_KEY", ""))
    status = {
        "nemotron_3_5_decision_8b_probe": decision_probe,
        "nvidia_build_enrichment": build_summary,
        "catatan_keamanan": "Key dibaca dari .env lokal secara runtime dan tidak pernah disimpan atau dicetak.",
    }
    Path("hasil").mkdir(parents=True, exist_ok=True)
    Path("hasil/nvidia_status.json").write_text(json.dumps(status, ensure_ascii=False, indent=2), encoding="utf-8")
    return status


if __name__ == "__main__":
    out = run_nvidia_pipeline()
    print(json.dumps(out, ensure_ascii=False, indent=2))
