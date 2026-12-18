import { search, type Match } from "./search.ts";
import { synthesize, type Synthesis } from "./model.ts";
import { examples } from "./examples.ts";

export type RequestData = { question: string; mode: "ai" | "search" | "example"; within?: string };
type AnswerState =
  | Synthesis
  | { state: "search" | "blocked" }
  | { state: "example"; claims: (typeof examples)[number]["claims"] };
export type Answer = RequestData & {
  hits: Match[];
  coverage: number;
  time: number;
  response: AnswerState;
};

export async function answer(input: RequestData, deps: Parameters<typeof synthesize>[2]): Promise<Answer> {
  const start = performance.now();
  const { results: hits, pass, coverage } = search(input.question, "context", input.within);
  const time = Math.round((performance.now() - start) * 10) / 10;
  const example = examples.find((e) => e.question === input.question);
  let response: AnswerState = { state: "blocked" };
  if (pass) {
    if (
      input.mode === "example" &&
      !input.within &&
      example?.claims.length &&
      example.claims.every((c) => hits.some((h) => h.id === c.id && h.text.includes(c.quote)))
    ) {
      response = { state: "example", claims: example.claims };
    } else if (input.mode === "ai") {
      response = await synthesize(input.question, hits, deps);
    } else response = { state: "search" };
  }
  return { ...input, hits, coverage, time, response };
}
