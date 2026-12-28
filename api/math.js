import { readPublicJson } from './_data.js';

export async function GET(request) {
  try {
    const url = new URL(request.url);
    const model = url.searchParams.get('model');
    const report = await readPublicJson('hasil/math_econ_10.json');
    if (model && report.models?.[model]) {
      return Response.json({ model, data: report.models[model] });
    }
    return Response.json(report);
  } catch (error) {
    console.error('math api error:', error);
    return Response.json({ error: 'Math-Econ report unavailable' }, { status: 500 });
  }
}
