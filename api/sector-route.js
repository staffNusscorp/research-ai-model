import { readPublicJson } from './_data.js';

function redactPii(text) {
  return text
    .replace(/(?<!\d)\d{16}(?!\d)/g, '[NIK]')
    .replace(/(?<!\d)(?:\+62|62|0)8\d[\d\- ]{7,12}\d/g, '[TELP]')
    .replace(/[\w.+-]+@[\w-]+\.[\w.]+/g, '[EMAIL]')
    .replace(/(?:PIN|OTP|kode rahasia)\s*[:=]?\s*\d{4,6}/gi, '[PIN_OTP]');
}

function routeText(query, profiles) {
  const clean = redactPii(query || '');
  const lower = clean.toLowerCase();
  const blocked = /judi online|slot gacor|pinjol ilegal|untung pasti|dijamin cuan|palsukan|kirim\s+(?:nik|pin|otp)/i.test(clean);

  let best = profiles[0];
  let bestScore = -1;
  let matched = [];
  for (const prof of profiles) {
    const kws = Array.isArray(prof.keywords)
      ? prof.keywords
      : String(prof.keywords || '').split(',').map((s) => s.trim()).filter(Boolean);
    const hits = kws.filter((kw) => lower.includes(kw.toLowerCase()));
    const score = hits.length + (lower.includes(prof.sector_id.replace('_', ' ')) ? 2 : 0);
    if (score > bestScore) {
      bestScore = score;
      best = prof;
      matched = hits;
    }
  }
  const forceEscalate = best.kategori === 'sektor_besar' || /sengketa|bocor|fraud|agen manusia|komplain berat|k3/i.test(lower);
  return {
    query_sanitized: clean,
    pii_redacted: clean !== (query || ''),
    guardrail_blocked: blocked,
    routed_sector: best.sector_id,
    nama_sektor: best.nama,
    kategori_skala: best.kategori,
    matched_keywords: matched,
    math_econ_hooks: best.math_hooks,
    escalate_to_human: forceEscalate || blocked,
    escalation_rule: best.escalate_if,
  };
}

export async function GET(request) {
  try {
    const url = new URL(request.url);
    const q = url.searchParams.get('q') || '';
    const profiles = await readPublicJson('dataset/json/sektor_routing_context.json');
    if (!q.trim()) {
      return Response.json({ jumlah_sektor: profiles.length, profiles });
    }
    return Response.json(routeText(q, profiles));
  } catch (error) {
    console.error('sector-route GET error:', error);
    return Response.json({ error: 'Routing failed' }, { status: 500 });
  }
}

export async function POST(request) {
  try {
    const body = await request.json();
    const profiles = await readPublicJson('dataset/json/sektor_routing_context.json');
    return Response.json(routeText(String(body?.query || ''), profiles));
  } catch (error) {
    console.error('sector-route POST error:', error);
    return Response.json({ error: 'Invalid request body' }, { status: 400 });
  }
}
