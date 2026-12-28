"""Ekspor semua dataset UMKM, ASR Indonesia, Chatbot Sektoral, NVIDIA Klasifikasi,
10 Perhitungan Matematika & Ekonomi, serta metrik pipeline 11 tahap ke CSV, JSON, JSONL, XLSX.
Jalankan: python ekspor.py
"""
from __future__ import annotations
import csv
import glob
import json
import os
from pathlib import Path
from typing import Dict, List

import openpyxl

B = "https://www.bps.go.id/id/pressrelease/2026/11/05/169700/ekonomi-indonesia-triwulan-iii-2026-tumbuh-5-47-persen--y-on-y-.html"
R5 = "https://www.bps.go.id/id/pressrelease/2026/02/05/2546"
Q = "https://www.statsindo.com/data/ekonomi/pertumbuhan-ekonomi-lapangan-usaha/"


def _read_csv(f: str) -> List[Dict]:
    with open(f, encoding="utf-8-sig") as fp:
        return list(csv.DictReader(fp))


def _read_jsonl(f: str) -> List[Dict]:
    p = Path(f)
    if not p.exists():
        return []
    return [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]


def _flatten_val(v):
    if isinstance(v, (dict, list)):
        return json.dumps(v, ensure_ascii=False)
    return v


def build_all_exports() -> Dict[str, int]:
    pdb: List[Dict] = []

    def add(s, p, v, u, cek):
        pdb.append(
            {
                "sektor": s,
                "periode": p,
                "pertumbuhan_persen": v,
                "basis": "tahunan (c-to-c)" if p == "2025" else "y-on-y",
                "sumber_url": u,
                "catatan": cek,
            }
        )

    for s, a, b in [
        ("Pertanian", 5.33, 0.46),
        ("Industri pengolahan", 5.30, 5.87),
        ("Konstruksi", 3.81, 6.42),
        ("Perdagangan", 5.49, 7.14),
        ("Transportasi & pergudangan", 8.78, 8.03),
        ("Akomodasi & makan minum", 7.41, 11.22),
        ("Informasi & komunikasi", 8.35, 7.13),
    ]:
        u25 = (
            "https://news.ddtc.co.id/berita/nasional/1817130/bps-umumkan-ekonomi-indonesia-pada-2025-tumbuh-511"
            if s.startswith("Transport")
            else "https://www.ntvnews.id/ekonomi/0187456/bps-ekonomi-indonesia-triwulan-iv-2025-tumbuh-539-persen"
            if s.startswith("Informasi")
            else "https://studiekonomi.com/ekonomi-indonesia/pertumbuhan-pdb-indonesia-2025-ekonomi-tumbuh-511-persen/"
        )
        add(s, "2025", a, u25, "angka BPS dikutip via media")
        add(s, "2026-Q3", b, Q, "angka BPS dikutip via agregator")
    for p, v, u in [
        ("2025", 5.11, R5),
        ("2026-Q1", 5.61, B),
        ("2026-Q2", 5.29, "https://informasi.com/data/infrms-29619/ekonomi-ri-tumbuh-547-persen-pada-triwulan-2026-apa-penopangnya"),
        ("2026-Q3", 5.47, B),
    ]:
        u_final = (
            "https://finance.detik.com/berita-ekonomi-bisnis/d-8739639/bps-jelaskan-ekonomi-kuartal-iii-2026-bisa-tumbuh-5-47-jauh-di-atas-proyeksi"
            if p == "2026-Q1"
            else u
        )
        add("PDB total", p, v, u_final, "")

    U = [
        ("UMKM semua sektor (Sakernas)", "2025-08", 56680235, "unit", "https://upgraded.id/jumlah-umkm-di-indonesia/", "dikutip dari Kementerian UMKM"),
        ("UMKM non-pertanian (SIDT-UMKM)", "2025-12-31", 30209069, "unit", "https://www.statsindo.com/data/ekonomi/umkm-indonesia/", "cakupan berbeda dari Sakernas"),
        ("Tenaga kerja UMKM non-pertanian", "2025-12-31", 45305983, "orang", "https://www.statsindo.com/data/ekonomi/umkm-indonesia/", ""),
        ("Merchant QRIS", "2026-11", 51300000, "merchant", "https://www.delikasia.com/headline-news/umkm-indonesia-ditopang-puluhan-juta-unit-usaha-mengapa-mayoritas-belum-naik-kelas", "atribusi BI via opini; verifikasi"),
        ("UMKM memakai AI (survei)", "2026", 36.8, "persen", "https://www.kompasiana.com/auliashabina/6b14e6ad34777c7e3a0a21b8/dampak-pertumbuhan-e-commerce-dan-umkm-digital-terhadap-ekonomi-indonesia", "sumber lemah; metodologi tidak diketahui"),
    ]
    stat = [dict(zip("indikator periode nilai satuan sumber_url catatan".split(), r)) for r in U]

    wb_sam = openpyxl.load_workbook("SAM_CAGR.xlsx", data_only=True).active
    sam_h = [c.value for c in wb_sam[1]]
    sam_rows = [dict(zip(sam_h, [c.value for c in r])) for r in wb_sam.iter_rows(min_row=2, max_row=9)]

    D: Dict[str, List[Dict]] = {
        "pdb_sektor_2025_2026": pdb,
        "statistik_umkm_2025_2026": stat,
        "katalog_dataset": _read_csv("katalog_dataset.csv"),
        "nusax_sentimen": [{"split": s, **r} for s in ("train", "valid", "test") for r in _read_csv(f"data/nusax/{s}.csv")],
        "sintetis_8sektor": [r for f in sorted(glob.glob("data/sektor/*.jsonl")) for r in _read_jsonl(f)],
        "preferensi_dpo_sintetis": _read_jsonl("data/preferensi_dpo_sintetis.jsonl"),
        "spesifikasi_alignment": [{"aturan": a} for a in json.loads(Path("data/spesifikasi_alignment.json").read_text(encoding="utf-8"))],
        "sam_cagr": sam_rows,
    }

    # New corpora & model analytics exports
    if Path("data/asr_research/asr_umkm_indonesia.jsonl").exists():
        raw_asr = _read_jsonl("data/asr_research/asr_umkm_indonesia.jsonl")
        D["asr_umkm_indonesia"] = [
            {
                "id": r["id"],
                "sektor": r["sektor"],
                "nama_sektor": r["nama_sektor"],
                "skala_usaha": r["skala_usaha"],
                "bahasa": r["bahasa"],
                "transcript_raw": r["transcript_raw"],
                "transcript_normalized": r["transcript_normalized"],
                "tips_umkm_dan_sektoral": r["tips_umkm_dan_sektoral"],
                "estimasi_durasi_detik": r["estimasi_durasi_detik"],
                "sample_rate_hz": r["audio_spec"]["sample_rate_hz"],
                "wav_path_template": r["audio_spec"]["wav_path_template"],
                "sumber": r["sumber"],
                "lisensi": r["lisensi"],
                "status_sintetis": r["status_sintetis"],
            }
            for r in raw_asr
        ]
    if Path("data/asr_research/asr_lexicon_normalisasi.jsonl").exists():
        D["asr_lexicon_normalisasi"] = _read_jsonl("data/asr_research/asr_lexicon_normalisasi.jsonl")
    if Path("data/chatbot_sektoral/sektor_routing_context.json").exists():
        profs = json.loads(Path("data/chatbot_sektoral/sektor_routing_context.json").read_text(encoding="utf-8"))
        D["sektor_routing_context"] = [
            {
                "sector_id": p["sector_id"],
                "nama": p["nama"],
                "kategori": p["kategori"],
                "keywords": ", ".join(p["keywords"]),
                "math_hooks": ", ".join(p["math_hooks"]),
                "escalate_if": p["escalate_if"],
            }
            for p in profs
        ]
    if Path("data/chatbot_sektoral/chatbot_dialog_sektoral.jsonl").exists():
        raw_chat = _read_jsonl("data/chatbot_sektoral/chatbot_dialog_sektoral.jsonl")
        D["chatbot_dialog_sektoral"] = [
            {k: _flatten_val(v) for k, v in r.items()} for r in raw_chat
        ]
    if Path("data/nvidia/nemotron_klasifikasi.jsonl").exists():
        D["nemotron_klasifikasi"] = _read_jsonl("data/nvidia/nemotron_klasifikasi.jsonl")
    if Path("hasil/math_econ_10.json").exists():
        m10 = json.loads(Path("hasil/math_econ_10.json").read_text(encoding="utf-8"))
        D["math_econ_10_ringkasan"] = [
            {
                "kode_model": k,
                "nama": v["nama"],
                "rumus": v["rumus"],
                "ringkasan_json": json.dumps({kk: vv for kk, vv in v.items() if kk not in ("nama", "rumus")}, ensure_ascii=False)[:3000],
            }
            for k, v in m10["models"].items()
        ]
    if Path("hasil/metrik.json").exists():
        met = json.loads(Path("hasil/metrik.json").read_text(encoding="utf-8"))
        D["pipeline_11_tahap_metrik"] = [
            {"tahap": k, "nilai_json": json.dumps(v, ensure_ascii=False)} for k, v in met.items()
        ]
    if Path("hasil/quantized_checkpoints_eval.json").exists():
        qc = json.loads(Path("hasil/quantized_checkpoints_eval.json").read_text(encoding="utf-8"))
        D["quantized_checkpoints_eval"] = qc.get("evaluations", [])
        D["quantized_checkpoints_layers"] = qc.get("layers", [])
    if Path("data/asr_research/audio_asr_trained_dataset.jsonl").exists():
        D["audio_asr_trained_dataset"] = _read_jsonl("data/asr_research/audio_asr_trained_dataset.jsonl")
    if Path("hasil/audio_asr_eval.json").exists():
        ae = json.loads(Path("hasil/audio_asr_eval.json").read_text(encoding="utf-8"))
        D["audio_asr_eval_summary"] = [
            {"metrik": k, "nilai": _flatten_val(v)} for k, v in ae.items()
        ]
    if Path("data/asr_research/audio_unified_manifest.jsonl").exists():
        D["audio_unified_manifest"] = _read_jsonl("data/asr_research/audio_unified_manifest.jsonl")
    if Path("data/asr_research/qc_worker_audio_report.jsonl").exists():
        D["qc_worker_audio_report"] = _read_jsonl("data/asr_research/qc_worker_audio_report.jsonl")
    if Path("hasil/ntp_mtp_experiments.json").exists():
        nm = json.loads(Path("hasil/ntp_mtp_experiments.json").read_text(encoding="utf-8"))
        D["ntp_vs_mtp_ablation"] = [nm["ntp_baseline"], nm["mtp_proposed"]]
    if Path("hasil/speech_dsp_physics_em.json").exists():
        sp = json.loads(Path("hasil/speech_dsp_physics_em.json").read_text(encoding="utf-8"))
        D["speech_dsp_physics_summary"] = [
            {"bagian": k, "ringkasan_json": json.dumps(v, ensure_ascii=False)[:3000]} for k, v in sp.items()
        ]
    if Path("hasil/audit_keseluruhan.json").exists():
        au = json.loads(Path("hasil/audit_keseluruhan.json").read_text(encoding="utf-8"))
        D["audit_keseluruhan_dedup"] = [{"metrik": k, "nilai": _flatten_val(v)} for k, v in au.items()]
    if Path("data/asr_research/openslr41_javanese_full_index.jsonl").exists():
        D["openslr41_javanese_full_index"] = _read_jsonl("data/asr_research/openslr41_javanese_full_index.jsonl")
    if Path("data/asr_research/corpora_ekstraksi_non_atika88.jsonl").exists():
        D["corpora_ekstraksi_non_atika88"] = _read_jsonl("data/asr_research/corpora_ekstraksi_non_atika88.jsonl")
    if Path("hasil/whisper_finetune_eval.json").exists():
        wf = json.loads(Path("hasil/whisper_finetune_eval.json").read_text(encoding="utf-8"))
        D["whisper_full_finetune_eval"] = [{"metrik": k, "nilai": _flatten_val(v)} for k, v in wf.items()]
    if Path("data/asr_research/whisper_sample_predictions.jsonl").exists():
        D["whisper_sample_predictions"] = _read_jsonl("data/asr_research/whisper_sample_predictions.jsonl")
    if Path("hasil/neural_tts_training_eval.json").exists():
        nt = json.loads(Path("hasil/neural_tts_training_eval.json").read_text(encoding="utf-8"))
        D["neural_tts_training_eval"] = [{"metrik": k, "nilai": _flatten_val(v)} for k, v in nt.items()]
    if Path("data/asr_research/tts_clear_trained_manifest.jsonl").exists():
        D["tts_clear_trained_manifest"] = _read_jsonl("data/asr_research/tts_clear_trained_manifest.jsonl")
    if Path("hasil/retrain_non_atika88_eval.json").exists():
        rn = json.loads(Path("hasil/retrain_non_atika88_eval.json").read_text(encoding="utf-8"))
        D["retrain_non_atika88_quantized"] = rn.get("after_retraining_quantized", [])
    if Path("hasil/full_duplex_training_eval.json").exists():
        fd = json.loads(Path("hasil/full_duplex_training_eval.json").read_text(encoding="utf-8"))
        D["full_duplex_training_eval"] = [{"metrik": k, "nilai": _flatten_val(v)} for k, v in fd.items()]
    if Path("hasil/tts_prosody_audit.json").exists():
        pa = json.loads(Path("hasil/tts_prosody_audit.json").read_text(encoding="utf-8"))
        D["tts_prosody_full_duplex_audit"] = [{"metrik": k, "nilai": _flatten_val(v)} for k, v in pa.items()]
    if Path("data/asr_research/tts_prosody_full_duplex_manifest.jsonl").exists():
        D["tts_prosody_full_duplex_manifest"] = _read_jsonl("data/asr_research/tts_prosody_full_duplex_manifest.jsonl")

    for x in ("csv", "json", "jsonl", "xlsx"):
        os.makedirs("dataset/" + x, exist_ok=True)

    counts: Dict[str, int] = {}
    for n, rows in D.items():
        if not rows:
            continue
        k = list(rows[0].keys())
        with open(f"dataset/csv/{n}.csv", "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, k)
            w.writeheader()
            w.writerows(rows)
        with open(f"dataset/json/{n}.json", "w", encoding="utf-8") as f:
            json.dump(rows, f, ensure_ascii=False, indent=1)
        with open(f"dataset/jsonl/{n}.jsonl", "w", encoding="utf-8") as f:
            f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
        wb = openpyxl.Workbook()
        t = wb.active
        t.title = n[:31]
        t.append(k)
        for r in rows:
            t.append([_flatten_val(r[c]) for c in k])
            for c in t[t.max_row]:
                if isinstance(c.value, str):
                    c.data_type = "s"
        for row in t.iter_rows():
            for c in row:
                c.font = openpyxl.styles.Font(name="Arial", bold=(c.row == 1))
        for i in range(len(k)):
            t.column_dimensions[openpyxl.utils.get_column_letter(i + 1)].width = 24
        t.freeze_panes = "A2"
        wb.save(f"dataset/xlsx/{n}.xlsx")
        assert (
            len(_read_jsonl(f"dataset/jsonl/{n}.jsonl"))
            == len(_read_csv(f"dataset/csv/{n}.csv"))
            == openpyxl.load_workbook(f"dataset/xlsx/{n}.xlsx").active.max_row - 1
            == len(rows)
        )
        counts[n] = len(rows)
        print(n, len(rows))

    # NOTE: Do NOT mirror copies into public/ in Git to avoid duplicate datasets & WAVs.
    # Vercel stages public/storage/ dynamically at build time via scripts/stage_vercel.mjs.
    return counts


if __name__ == "__main__":
    build_all_exports()
