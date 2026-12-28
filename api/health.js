import { listPublicFiles, readPublicJson } from './_data.js';

export async function GET() {
  try {
    const metrics = await readPublicJson('hasil/metrik.json');
    const jsonFiles = await listPublicFiles('dataset/json');
    return Response.json({
      status: 'ok',
      service: 'NussCorp UMKM & Multi-Sector Research AI Store',
      datasets_count: jsonFiles.length,
      pipeline_stages: Object.keys(metrics).length,
      timestamp: new Date().toISOString(),
    });
  } catch (error) {
    console.error('health check failed:', error);
    return Response.json({ status: 'error', message: String(error) }, { status: 500 });
  }
}
