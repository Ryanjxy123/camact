// Fixed offline codec replay. No captured command or program is evaluated.
const fs = require('node:fs');
const path = require('node:path');
const crypto = require('node:crypto');
const root = path.resolve(__dirname, '../..');
const sharp = require(path.join(root, '.tools/deepseek/node_modules/sharp'));
const value = JSON.parse(fs.readFileSync(0, 'utf8'));
const hash = data => crypto.createHash('sha256').update(data).digest('hex');
sharp.concurrency(1);
(async () => {
  if (!Array.isArray(value.size) || value.size.length !== 2 ||
      !value.size.every(n => Number.isInteger(n) && n >= 1 && n <= 8192)) throw Error('Invalid size');
  const original = fs.readFileSync(value.source);
  const normalized = await sharp(original, {limitInputPixels:40000000}).rotate()
    .toColourspace('srgb').jpeg({quality:85}).toBuffer();
  const metadata = await sharp(normalized).metadata();
  const edge = metadata.width >= metadata.height ? 'width' : 'height';
  const size = value.size[edge === 'width' ? 0 : 1];
  const output = await sharp(normalized, {limitInputPixels:40000000}).toColourspace('srgb')
    .resize({[edge]:size, withoutEnlargement:true}).jpeg({quality:85}).toBuffer();
  const actual = await sharp(output).metadata();
  const exact = actual.width === value.size[0] && actual.height === value.size[1] &&
    hash(output) === value.target_sha256;
  process.stdout.write(JSON.stringify(exact ? {
    engine:'sharp', versions:sharp.versions, pipeline:'normalized_jpeg85_long_edge_jpeg85',
    resize_axis:edge, normalization_quality:85, quality:85,
    original_sha256:hash(original), verification:'encoded_sha256_exact',
    replayed_sha256:hash(output), visible_source_fraction:1.0
  } : null));
})().catch(() => {process.stdout.write('null'); process.exitCode=1;});
