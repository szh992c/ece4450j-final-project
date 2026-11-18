/** Render the finalized PPTX, including its embedded chart workbooks. */
import fs from 'node:fs/promises';
import { createHash } from 'node:crypto';
import path from 'node:path';
import { pathToFileURL } from 'node:url';
const args = process.argv.slice(2);
const get = (name, fallback) => args.includes(name) ? args[args.indexOf(name) + 1] : fallback;
const root = get('--runtime-root', process.env.CODEX_PRIMARY_RUNTIME_ROOT);
if (!root) throw new Error('Pass --runtime-root (the dependencies directory).');
const { PresentationFile, FileBlob } = await import(pathToFileURL(path.resolve(root,
  'node/node_modules/@oai/artifact-tool/dist/artifact_tool.mjs')).href);
const source = path.resolve(get('--input', 'outputs/course-materials/deliverables/presentation.pptx'));
const output = path.resolve(get('--output', 'outputs/course-materials/review/final-slides'));
await fs.mkdir(path.dirname(output), { recursive: true });
await fs.mkdir(output);
const sha256 = bytes => createHash('sha256').update(bytes).digest('hex');
const sourceSha256 = sha256(await fs.readFile(source));
const deck = await PresentationFile.importPptx(await FileBlob.load(source));
const expectedSlides = Number(get('--expected-slide-count', '20'));
if (deck.slides.items.length !== expectedSlides) throw new Error(`Expected ${expectedSlides} slides.`);
const renders = [];
for (const [index, slide] of deck.slides.items.entries()) {
  const png = await deck.export({ slide, format: 'png', scale: 1.25 });
  const image = path.join(output, `slide-${String(index + 1).padStart(2, '0')}.png`);
  const bytes = new Uint8Array(await png.arrayBuffer());
  await fs.writeFile(image, bytes);
  renders.push({ page_number: index + 1, image, image_sha256: sha256(bytes) });
}
if (sha256(await fs.readFile(source)) !== sourceSha256) throw new Error('Presentation changed while rendering.');
await fs.writeFile(path.join(output, 'render-receipt.json'), JSON.stringify({
  source, source_sha256: sourceSha256, kind: 'pptx', renderer: '@oai/artifact-tool',
  argv: [process.execPath, ...process.argv.slice(1)], renders,
}, null, 2) + '\n');
console.log(JSON.stringify({ source, output, renderedSlides: deck.slides.items.length }));
