import { readPublicJson } from './_data.js';

export async function GET() {
  try {
    const [metrik, nvidiaStatus, quantized, audioAsr, ntpMtp, qcSum, audit] = await Promise.all([
      readPublicJson('hasil/metrik.json'),
      readPublicJson('hasil/nvidia_status.json'),
      readPublicJson('hasil/quantized_checkpoints_eval.json').catch(() => null),
      readPublicJson('hasil/audio_asr_eval.json').catch(() => null),
      readPublicJson('hasil/ntp_mtp_experiments.json').catch(() => null),
      readPublicJson('hasil/audio_qc_manifest_summary.json').catch(() => null),
      readPublicJson('hasil/audit_keseluruhan.json').catch(() => null),
    ]);
    return Response.json({
      pipeline_11_tahap: metrik,
      nvidia_build: nvidiaStatus,
      quantized_checkpoints: quantized,
      audio_asr_eval: audioAsr,
      ntp_vs_mtp: ntpMtp,
      audio_qc_manifest: qcSum,
      audit_dedup: audit,
    });
  } catch (error) {
    console.error('metrics api error:', error);
    return Response.json({ error: 'Metrics unavailable' }, { status: 500 });
  }
}
