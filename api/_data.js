import fs from 'node:fs/promises';
import path from 'node:path';

export async function readPublicJson(relPath) {
  const full = path.join(process.cwd(), 'public', relPath);
  const raw = await fs.readFile(full, 'utf8');
  return JSON.parse(raw);
}

export async function listPublicFiles(relDir) {
  const dir = path.join(process.cwd(), 'public', relDir);
  const entries = await fs.readdir(dir, { withFileTypes: true });
  return entries.filter((e) => e.isFile()).map((e) => e.name).sort();
}
