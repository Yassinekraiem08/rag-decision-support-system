import { stemmer } from "stemmer";
import corpus from "./index.json" with { type: "json" };
import papers from "./papers.json" with { type: "json" };

export type Passage = (typeof corpus.passages)[number];
export type Match = Passage & { score: number; terms: string[]; title: string };
export const digest = corpus.digest;
export const count = corpus.passages.length;

const stops = new Set(
  (
    "the and but why how who what that where which when was were are for can could should " +
    "from this those these its does did have has had with without than into only about some much many " +
    "their they them you will would any been also there between such use used using give show get " +
    "tell explain paper papers authors work study research according describe discuss each list " +
    "our your please find same make more most both over under across other"
  ).split(" "),
);

function tokenize(text: string) {
  const parts =
    text
      .toLowerCase()
      .normalize("NFKD")
      .match(/[a-z0-9]+/g) ?? [];
  return parts
    .filter((t) => (t.length > 2 || /^(ai|3d|rl|[0-9]+)$/.test(t)) && !stops.has(t))
    .map((t) => stemmer(t));
}
const pairs = (terms: string[]) => terms.slice(1).map((term, i) => terms[i] + " " + term);
const frequencies = new Map<string, number>();
const metadata = new Map(papers.map((p) => [p.key, { title: p.title, terms: new Set(tokenize(p.title)) }]));
const documents = corpus.passages.map((chunk) => {
  const words = tokenize(chunk.text);
  const terms = new Map<string, number>();
  for (const word of words) terms.set(word, (terms.get(word) ?? 0) + 1);
  for (const word of terms.keys()) frequencies.set(word, (frequencies.get(word) ?? 0) + 1);
  return {
    chunk,
    doc: metadata.get(chunk.key)!,
    terms,
    phrases: new Set(pairs(words)),
    length: words.length,
  };
});
const averageLength = documents.reduce((n, d) => n + d.length, 0) / count;
const idf = (word: string) => Math.log((count + 1) / ((frequencies.get(word) ?? 0) + 0.5));

/** Rank before gating so an abstention can't erase a miss in evaluation. */
export function search(question: string, method: "bm25" | "context" = "context", within?: string) {
  const words = tokenize(question);
  const unique = Array.from(new Set(words)).slice(0, 36);
  const phrases = Array.from(new Set(pairs(words))).slice(0, 35);
  const weighted = unique.map((word) => ({ word, weight: idf(word) }));
  // In short definitions, common mentions within one paper can make its name look generic.
  const named =
    method === "context" && unique.length === 1
      ? papers.find((p) => p.title.includes(":") && tokenize(p.title.split(":")[0]).join(" ") === unique[0])
          ?.key
      : undefined;
  const ranked = [];
  for (const { chunk, doc, terms, phrases: present, length } of documents) {
    if (within && within !== chunk.key) continue;
    let score = 0,
      coverage = 0,
      best = 0,
      titleBoost = 0;
    const matched: string[] = [];
    const norm = 1.2 * (0.25 + (0.75 * length) / averageLength);
    for (const { word, weight } of weighted) {
      const hits = terms.get(word) ?? 0;
      if (hits) {
        score += (weight * hits * 2.2) / (hits + norm);
        best = Math.max(best, weight);
        matched.push(word);
      }
      if (doc.terms.has(word)) titleBoost += weight;
      if (hits || (method === "context" && doc.terms.has(word))) coverage++;
    }
    if (!matched.length) continue;
    if (method === "context") {
      score += 0.65 * titleBoost + 3 * phrases.filter((p) => present.has(p)).length;
      if (named === chunk.key && chunk.page === 1) score += 6;
      score *= 0.65 + (0.35 * coverage) / unique.length;
    }
    ranked.push({ chunk, title: doc.title, score, matched, best, coverage });
  }
  ranked.sort((a, b) => b.score - a.score);
  const results: Match[] = [];
  const seen = new Set<string>();
  for (const hit of ranked) {
    const page = hit.chunk.key + "-" + hit.chunk.page;
    if (method === "context" && seen.has(page)) continue;
    seen.add(page);
    results.push({ ...hit.chunk, title: hit.title, score: +hit.score.toFixed(2), terms: hit.matched });
    if (results.length === 3) break;
  }
  // Missing words stay in the denominator. One common word alone is insufficient.
  const top = ranked[0];
  const coverage = top ? top.coverage / unique.length : 0;
  const pass =
    !!top &&
    coverage >= 0.5 &&
    (top.chunk.key === named ||
      (top.best >= 1.5 && (top.matched.length >= 2 || (unique.length <= 2 && top.best >= 3))));
  return { results, pass, coverage, terms: unique.length };
}
