#!/usr/bin/env node
/**
 * Reproducible script to vendor Microsoft Animated Fluent Emojis (MIT License)
 * from https://github.com/Tarikul-Islam-Anik/Animated-Fluent-Emojis into
 * `web/public/emojis/` so Ping runs 100% offline with zero CDN dependencies.
 *
 * Usage:
 *   node web/scripts/fetch-emojis.mjs
 */
import fs from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const OUT_DIR = path.resolve(__dirname, '../public/emojis');
const RAW_BASE =
  'https://raw.githubusercontent.com/Tarikul-Islam-Anik/Animated-Fluent-Emojis/master/';

/** @type {Array<{ state: string; file: string; remotePath: string; label: string }>} */
export const EMOJI_MANIFEST = [
  {
    state: 'idle',
    file: 'idle.png',
    remotePath: 'Emojis/Hand gestures/Hand with Fingers Splayed.png',
    label: 'Hand with Fingers Splayed',
  },
  {
    state: 'absent',
    file: 'absent.png',
    remotePath: 'Emojis/Smilies/Sleeping Face.png',
    label: 'Sleeping Face',
  },
  {
    state: 'wave',
    file: 'wave.png',
    remotePath: 'Emojis/Hand gestures/Waving Hand.png',
    label: 'Waving Hand',
  },
  {
    state: 'push',
    file: 'push.png',
    remotePath: 'Emojis/Hand gestures/Raised Hand.png',
    label: 'Raised Hand',
  },
  {
    state: 'pull',
    file: 'pull.png',
    remotePath: 'Emojis/Hand gestures/Palm Up Hand.png',
    label: 'Palm Up Hand',
  },
  {
    state: 'hold',
    file: 'hold.png',
    remotePath: 'Emojis/Hand gestures/Raised Back of Hand.png',
    label: 'Raised Back of Hand',
  },
  {
    state: 'double_tap',
    file: 'double_tap.png',
    remotePath: 'Emojis/Hand gestures/Index Pointing Up.png',
    label: 'Index Pointing Up',
  },
  {
    state: 'orbit',
    file: 'orbit.png',
    remotePath: 'Emojis/Hand gestures/OK Hand.png',
    label: 'OK Hand',
  },
  {
    state: 'swipe',
    file: 'swipe.png',
    remotePath: 'Emojis/Hand gestures/Backhand Index Pointing Right.png',
    label: 'Backhand Index Pointing Right',
  },
  {
    state: 'calibrating',
    file: 'calibrating.png',
    remotePath: 'Emojis/Hand gestures/Ear.png',
    label: 'Ear',
  },
];

const PNG_MAGIC = Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]);

function parseApngMeta(buf) {
  if (buf.length < 24 || !buf.subarray(0, 8).equals(PNG_MAGIC)) {
    throw new Error('Invalid PNG signature');
  }
  const width = buf.readUInt32BE(16);
  const height = buf.readUInt32BE(20);
  let numFrames = 0;
  let offset = 8;
  while (offset + 8 <= buf.length) {
    const length = buf.readUInt32BE(offset);
    const type = buf.toString('ascii', offset + 4, offset + 8);
    if (type === 'acTL' && length >= 4) {
      numFrames = buf.readUInt32BE(offset + 8);
      break;
    }
    offset += 12 + length;
  }
  return { width, height, numFrames };
}

async function fetchOne(entry) {
  const encodedPath = entry.remotePath
    .split('/')
    .map((seg) => encodeURIComponent(seg))
    .join('/');
  const url = RAW_BASE + encodedPath;
  const res = await fetch(url, { headers: { 'User-Agent': 'ping-emoji-fetch' } });
  if (!res.ok) {
    throw new Error(`Failed ${entry.state} (${url}): HTTP ${res.status}`);
  }
  const buf = Buffer.from(await res.arrayBuffer());
  if (buf.length <= 10 * 1024) {
    throw new Error(`File too small for ${entry.state}: ${buf.length} bytes`);
  }
  const meta = parseApngMeta(buf);
  if (meta.numFrames < 2) {
    throw new Error(`Asset for ${entry.state} is not animated (numFrames=${meta.numFrames})`);
  }
  const dest = path.join(OUT_DIR, entry.file);
  await fs.writeFile(dest, buf);
  return { ...entry, bytes: buf.length, ...meta };
}

async function main() {
  await fs.mkdir(OUT_DIR, { recursive: true });
  const results = [];
  for (const entry of EMOJI_MANIFEST) {
    const info = await fetchOne(entry);
    results.push(info);
    console.log(
      `✓ ${info.state.padEnd(12)} -> ${info.file.padEnd(16)} ${String(Math.round(info.bytes / 1024)).padStart(4)} KB  ${info.width}×${info.height}  ${info.numFrames} frames  (${info.label})`,
    );
  }
  const totalKb = Math.round(results.reduce((acc, r) => acc + r.bytes, 0) / 1024);
  console.log(`\nVendored ${results.length} Animated Fluent Emojis (${totalKb} KB total) into web/public/emojis/`);
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
