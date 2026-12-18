import test from "node:test";
import assert from "node:assert/strict";
import { answer } from "../lib/answer.ts";
import { search } from "../lib/search.ts";
import { examples } from "../lib/examples.ts";
import { makeHandler } from "../lib/handler.ts";
import index from "../lib/index.json" with { type: "json" };
import papers from "../lib/papers.json" with { type: "json" };

test("page coordinates point to indexed papers and unique passages", () => {
  const ids = new Set();
  for (const p of index.passages) {
    const paper = papers.find((k) => k.key === p.key);
    assert.ok(paper && p.page > 0 && p.page <= paper.pages);
    assert.equal(ids.has(p.id), false);
    ids.add(p.id);
    assert.ok(p.boxes.length && p.boxes.every((b) => b.length === 4 && b.every(Number.isFinite)));
  }
});
test("example answers must be backed by quotes the live search actually returned", async () => {
  for (const { question, claims } of examples) {
    const res = await answer({ mode: "example", question }, { getToken: async () => assert.fail() });
    assert.equal(res.response.state, claims.length ? "example" : "blocked");
    for (const c of claims) assert.ok(res.hits.find((x) => x.id === c.id).text.includes(c.quote));
  }
});
test("the lexical gate declines weak support before asking for a token", async () => {
  let called = false;
  const r = await answer(
    { mode: "ai", question: examples.at(-1).question },
    {
      getToken: async () => {
        called = true;
      },
    },
  );
  assert.equal(r.response.state, "blocked");
  assert.equal(called, false);
  assert.equal(search("???").pass, false);
});
test("ranking honors a selected paper and displays at most one passage per page", () => {
  const { results } = search("What is the control policy for a robot?", "context", "scale");
  assert.ok(results.length && results.every((r) => r.key === "scale"));
  assert.equal(new Set(results.map((p) => p.page)).size, results.length);
});
const handler = makeHandler(async () => {
  throw Error("Offline");
});
function post(data, origin = "http://localhost") {
  return handler(
    new Request("http://localhost/api/ask", {
      method: "POST",
      headers: { origin, "content-type": "application/json" },
      body: JSON.stringify(data),
    }),
  );
}
test("input validation rejects foreign origins, overrides and oversized bodies", async () => {
  for (const data of [
    {},
    { question: "why", mode: "ai", price: 0 },
    { question: "a".repeat(5000), mode: "search" },
    { question: "why", mode: "ai", within: "missing" },
  ])
    assert.equal((await post(data)).status, 400);
  assert.equal((await post({}, "https://other.example")).status, 403);
});
test("failed generation keeps the ranked passages, and rate limits leave search available", async () => {
  const query = { mode: "ai", question: examples[0].question };
  const data = await (await post(query)).json();
  assert.equal(data.response.state, "unavailable");
  assert.equal(data.hits.length, 3);
  for (let n = 1; n < 5; n++) await post(query);
  assert.equal((await post(query)).status, 429);
  assert.equal((await post({ ...query, mode: "search" })).status, 200);
});

test("a short paper name opens the first page even if it appears frequently", () => {
  for (const name of ["MA-EgoQA", "CarbonPATH"]) {
    const r = search("What is " + name + "?");
    assert.ok(r.pass && r.results[0].title.startsWith(name));
    assert.equal(r.results[0].page, 1);
  }
});
