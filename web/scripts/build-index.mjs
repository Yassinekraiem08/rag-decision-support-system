// Regenerate from the versioned PDFs. Page numbers always count from the first PDF page.
import { readFile, mkdir, writeFile } from "node:fs/promises";
import { resolve, sep } from "node:path";
import { createHash } from "node:crypto";
import { createCanvas } from "@napi-rs/canvas";
import { getDocument, VerbosityLevel } from "pdfjs-dist/legacy/build/pdf.mjs";
import papers from "../lib/papers.json" with { type: "json" };

const render = process.argv.includes("--render");
const passages = [];
const directory = resolve("node_modules/pdfjs-dist");
const hash = createHash("sha256");
if (render) await mkdir("public/pages", { recursive: true });

function chunks(items, viewport) {
  const lines = [];
  for (const it of items) {
    if (!it.str?.trim() || it.transform[0] <= 0 || !it.height) continue;
    const [x, y] = viewport.convertToViewportPoint(...it.transform.slice(4));
    const last = lines.at(-1);
    // Join glyph runs on the same baseline, but never join adjacent columns.
    if (last && Math.abs(last.y - y) < 2.5 && x >= last.right - 2 && x - last.right < 10) {
      last.text += (x - last.right > 1.5 ? " " : "") + it.str;
      last.right = x + it.width;
    } else {
      lines.push({ text: it.str, x, y, right: x + it.width, h: it.height });
    }
  }
  const blocks = [];
  let start = 0;
  const pct = (n) => Math.round(n * 10000) / 100;
  while (start < lines.length) {
    let text = "",
      end = start;
    const boxes = [];
    while (end < lines.length && text.length < 950) {
      const l = lines[end++];
      const s = l.text.normalize("NFKC").trim();
      if (!s || /^\d{1,3}$/.test(s)) continue;
      if (text.endsWith("-") && /^[a-z]/.test(s)) text = text.slice(0, -1);
      else if (text) text += " ";
      text += s;
      boxes.push([
        pct(l.x / viewport.width),
        pct((l.y - l.h * 0.85) / viewport.height),
        pct((l.right - l.x) / viewport.width),
        pct(l.h / viewport.height),
      ]);
      if (text.length >= 620 && /[.?!]$/.test(s)) break;
    }
    text = text.replace(/\s+/g, " ").trim();
    if (text.length > 65) blocks.push({ text, boxes });
    if (end >= lines.length) break;
    start = Math.max(start + 1, end - 3);
  }
  return blocks;
}

for (const paper of papers) {
  const bytes = await readFile(resolve("../docs/arxiv", paper.file));
  hash.update(bytes);
  const task = getDocument({
    data: new Uint8Array(bytes),
    useSystemFonts: false,
    standardFontDataUrl: directory + sep + "standard_fonts" + sep,
    wasmUrl: directory + sep + "wasm" + sep,
    verbosity: VerbosityLevel.ERRORS,
  });
  const pdf = await task.promise;
  if (pdf.numPages !== paper.pages) throw new Error("Page count changed for " + paper.file);
  for (let i = 1; i <= pdf.numPages; i++) {
    const page = await pdf.getPage(i);
    const viewport = page.getViewport({ scale: 1 });
    const { items } = await page.getTextContent();
    const blocks = chunks(items, viewport);
    blocks.forEach((b, k) =>
      passages.push({
        id: paper.key + "-" + i + "-" + k,
        key: paper.key,
        page: i,
        ...b,
      }),
    );
    if (render) {
      const view = page.getViewport({ scale: 1120 / viewport.width });
      const canvas = createCanvas(Math.round(view.width), Math.round(view.height));
      await page.render({ canvas, canvasContext: canvas.getContext("2d"), viewport: view }).promise;
      await writeFile("public/pages/" + paper.key + "-" + i + ".webp", await canvas.encode("webp", 84));
      canvas.width = canvas.height = 1;
    }
    page.cleanup();
  }
  await task.destroy();
}
await writeFile("lib/index.json", JSON.stringify({ digest: hash.digest("hex"), passages }));
console.log(papers.length + " papers, " + passages.length + " passages indexed.");
