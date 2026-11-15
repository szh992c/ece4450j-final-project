/** Render the finalized PPTX, including its embedded chart workbooks. */
import fs from 'node:fs/promises';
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
await fs.mkdir(output, { recursive: true });
const deck = await PresentationFile.importPptx(await FileBlob.load(source));
if (deck.slides.items.length !== 20) throw new Error('Expected 20 slides.');
for (const [index, slide] of deck.slides.items.entries()) {
  const png = await deck.export({ slide, format: 'png', scale: 1.25 });
  await fs.writeFile(path.join(output, `slide-${String(index + 1).padStart(2, '0')}.png`),
    new Uint8Array(await png.arrayBuffer()));
}
console.log(JSON.stringify({ source, output, renderedSlides: 20 }));
