import fs from 'node:fs/promises';
import path from 'node:path';

async function resolvePath(relPath) {
  const candidates = [
    path.join(process.cwd(), relPath),
    path.join(process.cwd(), 'public', 'storage', relPath),
  ];
  for (const p of candidates) {
    try {
      await fs.access(p);
      return p;
    } catch {
      // try next
    }
  }
  throw new Error(`Not found: ${relPath}`);
}

export async function readPublicJson(relPath) {
  const full = await resolvePath(relPath);
  const raw = await fs.readFile(full, 'utf8');
  return JSON.parse(raw);
}

export async function listPublicFiles(relDir) {
  const dir = await resolvePath(relDir);
  const entries = await fs.readdir(dir, { withFileTypes: true });
  return entries.filter((e) => e.isFile()).map((e) => e.name).sort();
}
