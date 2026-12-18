// Score retrieval before the gate. The labels and model never enter the index.
import assert from "node:assert/strict";
import { readFile, writeFile } from "node:fs/promises";
import { createHash } from "node:crypto";
import { search, count, digest } from "../lib/search.ts";
import papers from "../lib/papers.json" with { type: "json" };
const data = await readFile("../evaluation/datasets/paper_search.json");
const questions = JSON.parse(data);
assert.equal(new Set(questions.map((q) => q.id)).size, 48);
assert.equal(new Set(questions.map((q) => q.question)).size, 48);
assert.equal(questions.length, 48);
for (const paper of papers) assert.equal(questions.filter((q) => q.file === paper.file).length, 3);

function score(q, method) {
  const { results, pass } = search(q.question, method);
  const paper = papers.find((p) => p.file === q.file);
  if (q.file !== null) {
    assert.ok(paper && q.evidence && q.pages.length);
    assert.ok(q.pages.every((p) => Number.isInteger(p) && p >= 1 && p <= paper.pages));
  } else assert.equal(q.pages.length, 0);
  return {
    paperRank: results.findIndex((h) => h.key === paper?.key) + 1,
    pageRank: results.findIndex((h) => h.key === paper?.key && q.pages.includes(h.page)) + 1,
    returned: results.map((h) => h.id),
    pass,
  };
}
const rows = questions.map((q) => ({
  id: q.id,
  question: q.question,
  file: q.file,
  pages: q.pages,
  bm25: score(q, "bm25"),
  context: score(q, "context"),
}));
const positives = rows.filter((r) => r.file);
const negatives = rows.filter((r) => !r.file);
function aggregate(key) {
  return {
    firstPaper: positives.filter((r) => r[key].paperRank === 1).length,
    top3Paper: positives.filter((r) => r[key].paperRank > 0).length,
    firstPage: positives.filter((r) => r[key].pageRank === 1).length,
    top3Page: positives.filter((r) => r[key].pageRank > 0).length,
    blocked: negatives.filter((r) => !r[key].pass).length,
    falseRefusals: positives.filter((r) => !r[key].pass).length,
    top3PageAfterGate: positives.filter((r) => r[key].pass && r[key].pageRank > 0).length,
  };
}
const metrics = {
  answerable: positives.length,
  negative: negatives.length,
  bm25: aggregate("bm25"),
  context: aggregate("context"),
};
const report = {
  corpusSha256: digest,
  labelsSha256: createHash("sha256").update(data).digest("hex"),
  passages: count,
  metrics,
  rows,
};
const out = "lib/results.json";
console.log(metrics);
if (process.argv.includes("--check")) {
  assert.deepEqual(
    report,
    JSON.parse(await readFile(out, "utf8")),
    "Evaluation drift. Inspect updated results before publishing.",
  );
} else {
  await writeFile(out, JSON.stringify(report, null, 2) + "\n");
}
