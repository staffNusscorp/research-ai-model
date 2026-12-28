import { listPublicFiles, readPublicJson } from './_data.js';

export async function GET(request) {
  try {
    const url = new URL(request.url);
    const name = url.searchParams.get('name');
    const limit = Math.min(200, Math.max(1, Number(url.searchParams.get('limit') || 50)));

    if (!name) {
      const formats = ['csv', 'json', 'jsonl', 'xlsx'];
      const catalog = {};
      for (const fmt of formats) {
        catalog[fmt] = (await listPublicFiles(`dataset/${fmt}`)).map((f) => ({
          file: f,
          url: `/storage/dataset/${fmt}/${f}`,
        }));
      }
      return Response.json({ formats, catalog });
    }

    const safeName = name.replace(/[^a-zA-Z0-9_-]/g, '');
    const rows = await readPublicJson(`dataset/json/${safeName}.json`);
    return Response.json({
      dataset: safeName,
      total_rows: Array.isArray(rows) ? rows.length : 1,
      returned_rows: Array.isArray(rows) ? rows.slice(0, limit) : rows,
      downloads: {
        csv: `/storage/dataset/csv/${safeName}.csv`,
        json: `/storage/dataset/json/${safeName}.json`,
        jsonl: `/storage/dataset/jsonl/${safeName}.jsonl`,
        xlsx: `/storage/dataset/xlsx/${safeName}.xlsx`,
      },
    });
  } catch (error) {
    console.error('datasets api error:', error);
    return Response.json({ error: 'Dataset not found or failed to load' }, { status: 404 });
  }
}
