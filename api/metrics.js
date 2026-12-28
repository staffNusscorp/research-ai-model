import { readPublicJson } from './_data.js';

export async function GET() {
  try {
    const [metrik, nvidiaStatus, quantized, audioAsr, ntpMtp, qcSum, audit, whisperFt, neuralTts, retrainNonAtika, fullDuplex, ttsProsody] = await Promise.all([
      readPublicJson('hasil/metrik.json'),
      readPublicJson('hasil/nvidia_status.json'),
      readPublicJson('hasil/quantized_checkpoints_eval.json').catch(() => null),
      readPublicJson('hasil/audio_asr_eval.json').catch(() => null),
      readPublicJson('hasil/ntp_mtp_experiments.json').catch(() => null),
      readPublicJson('hasil/audio_qc_manifest_summary.json').catch(() => null),
      readPublicJson('hasil/audit_keseluruhan.json').catch(() => null),
      readPublicJson('hasil/whisper_finetune_eval.json').catch(() => null),
      readPublicJson('hasil/neural_tts_training_eval.json').catch(() => null),
      readPublicJson('hasil/retrain_non_atika88_eval.json').catch(() => null),
      readPublicJson('hasil/full_duplex_training_eval.json').catch(() => null),
      readPublicJson('hasil/tts_prosody_audit.json').catch(() => null),
    ]);
    return Response.json({
      pipeline_11_tahap: metrik,
      nvidia_build: nvidiaStatus,
      quantized_checkpoints: quantized,
      audio_asr_eval: audioAsr,
      ntp_vs_mtp: ntpMtp,
      audio_qc_manifest: qcSum,
      audit_dedup: audit,
      whisper_full_finetune_eval: whisperFt,
      neural_tts_training_eval: neuralTts,
      retrain_non_atika88_eval: retrainNonAtika,
      full_duplex_training_eval: fullDuplex,
      tts_prosody_audit: ttsProsody,
    });
  } catch (error) {
    console.error('metrics api error:', error);
    return Response.json({ error: 'Metrics unavailable' }, { status: 500 });
  }
}
