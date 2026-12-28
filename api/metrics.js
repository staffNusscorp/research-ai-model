import { readPublicJson } from './_data.js';

export async function GET() {
  try {
    const [metrik, nvidiaStatus] = await Promise.all([
      readPublicJson('hasil/metrik.json'),
      readPublicJson('hasil/nvidia_status.json'),
    ]);
    return Response.json({
      pipeline_11_tahap: metrik,
      nvidia_build: nvidiaStatus,
    });
  } catch (error) {
    console.error('metrics api error:', error);
    return Response.json({ error: 'Metrics unavailable' }, { status: 500 });
  }
}
