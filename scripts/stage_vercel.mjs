import fs from 'node:fs/promises';
import path from 'node:path';

const root = process.cwd();
const storage = path.join(root, 'public', 'storage');

async function copyDir(src, dst) {
  await fs.mkdir(dst, { recursive: true });
  const entries = await fs.readdir(src, { withFileTypes: true });
  for (const e of entries) {
    const s = path.join(src, e.name);
    const d = path.join(dst, e.name);
    if (e.isDirectory()) {
      await copyDir(s, d);
    } else if (e.isFile()) {
      await fs.copyFile(s, d);
    }
  }
}

await fs.rm(storage, { recursive: true, force: true });
await fs.mkdir(storage, { recursive: true });

for (const folder of ['dataset', 'hasil', 'audio_wav_qc']) {
  const src = path.join(root, folder);
  try {
    await fs.access(src);
    await copyDir(src, path.join(storage, folder));
  } catch {
    // skip optional missing directory
  }
}
console.log('Staged Vercel storage at public/storage');
