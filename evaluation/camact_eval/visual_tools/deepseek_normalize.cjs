// Fixed bounded replay of dsh 0.2.1-rc.2 attachment normalization.
// No captured program is executed. Larger/resized images use existing readers.
const fs = require('node:fs');
const path = require('node:path');
const crypto = require('node:crypto');
const root = path.resolve(__dirname, '../..');
const sharp = require(path.join(root, '.tools/deepseek/node_modules/sharp'));
sharp.concurrency(1);
const hash = data => crypto.createHash('sha256').update(data).digest('hex');
(async () => {
  const value = JSON.parse(fs.readFileSync(0, 'utf8'));
  const data = fs.readFileSync(value.source);
  const image = sharp(data, {failOn:'error', limitInputPixels:false});
  const metadata = await image.metadata();
  const swapped = metadata.orientation >= 5;
  const width = swapped ? metadata.height : metadata.width;
  const height = swapped ? metadata.width : metadata.height;
  if (metadata.format !== 'jpeg' || metadata.hasAlpha || (metadata.pages || 1) !== 1 ||
      width * height > 4194304 || Math.max(width,height) > 8192) throw Error('Unsupported source');
  const encoded = await image.rotate().toColourspace('srgb')
    .resize({width,height,fit:'inside',withoutEnlargement:true}).jpeg({quality:85}).toBuffer();
  if (encoded.length > 4194304 || hash(encoded) !== value.target_sha256) {
    process.stdout.write('null'); return;
  }
  process.stdout.write(JSON.stringify({verification:'encoded_sha256_exact',
    engine:'dsh_attachment_normalization', producer_version:'0.2.1-rc.2',
    pipeline:'rotate_srgb_inside_original_dimensions_jpeg85',
    original_sha256:hash(data), replayed_sha256:hash(encoded),
    width,height,bytes:encoded.length,versions:sharp.versions,visible_source_fraction:1.0}));
})().catch(() => {process.stdout.write('null'); process.exitCode=1;});
