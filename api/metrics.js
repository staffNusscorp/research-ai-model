import { readPublicJson } from './_data.js';

export async function GET() {
  try {
    const [metrik, nvidiaStatus, quantized, audioAsr] = await Promise.all([
      readPublicJson('hasil/metrik.json'),
      readPublicJson('hasil/nvidia_status.json'),
      readPublicJson('hasil/quantized_checkpoints_eval.json').catch(() => null),
      readPublicJson('hasil/audio_asr_eval.json').catch(() => null),
    ]);
    return Response.json({
      pipeline_11_tahap: metrik,
      nvidia_build: nvidiaStatus,
      quantized_checkpoints: quantized,
      audio_asr_eval: audioAsr,
    });
  } catch (error) {
    console.error('metrics api error:', error);
    return Response.json({ error: 'Metrics unavailable' }, { status: 500 });
  }
}
