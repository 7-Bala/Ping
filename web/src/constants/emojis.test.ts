import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { describe, expect, it } from 'vitest';
import { ALL_EMOJI_ENTRIES } from './emojis';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const PUBLIC_EMOJIS_DIR = path.resolve(__dirname, '../../public/emojis');
const PNG_MAGIC = Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]);

function readApngFrameCount(buf: Buffer): number {
  let offset = 8;
  while (offset + 8 <= buf.length) {
    const length = buf.readUInt32BE(offset);
    const type = buf.toString('ascii', offset + 4, offset + 8);
    if (type === 'acTL' && length >= 4) {
      return buf.readUInt32BE(offset + 8);
    }
    offset += 12 + length;
  }
  return 0;
}

describe('vendored Animated Fluent Emojis manifest', () => {
  it('defines 10 distinct states with unique files', () => {
    expect(ALL_EMOJI_ENTRIES.length).toBe(10);
    expect(new Set(ALL_EMOJI_ENTRIES.map((e) => e.state)).size).toBe(10);
    expect(new Set(ALL_EMOJI_ENTRIES.map((e) => e.file)).size).toBe(10);
  });

  it('has valid animated APNG files (> 10 KB, >= 2 frames) vendored locally for offline use', () => {
    for (const entry of ALL_EMOJI_ENTRIES) {
      const fullPath = path.join(PUBLIC_EMOJIS_DIR, entry.file);
      expect(fs.existsSync(fullPath), `${entry.file} missing`).toBe(true);
      const buf = fs.readFileSync(fullPath);
      expect(buf.length, `${entry.file} too small`).toBeGreaterThan(10 * 1024);
      expect(buf.subarray(0, 8).equals(PNG_MAGIC), `${entry.file} invalid PNG header`).toBe(true);
      expect(readApngFrameCount(buf), `${entry.file} not animated`).toBeGreaterThanOrEqual(2);
    }
  });
});
