import { useState } from "react";
import { ArrowUpRight, ArrowRight } from "lucide-react";
import report from "@/lib/results.json";
import { repo } from "./reader";

const items = [
  ["firstPaper", "Correct paper ranked first"],
  ["firstPage", "Labeled page ranked first"],
  ["top3Page", "Labeled page in top three"],
  ["top3PageAfterGate", "Labeled page in top three after gate"],
  ["blocked", "Unsupported questions blocked"],
  ["falseRefusals", "Answerable questions blocked"],
] as const;
const m = report.metrics;
const filters = ["All questions", "Page misses", "False refusals", "Unsupported passed"];
export default function Evaluation({ run }: { run: (q: string) => void }) {
  const [f, setF] = useState(0);
  const rows = report.rows.filter(
    (r) => [true, r.file && !r.context.pageRank, r.file && !r.context.pass, !r.file && r.context.pass][f],
  );
  return (
    <section className="evaluation">
      <h1>
        Retrieval <em>evaluation</em>
      </h1>
      <p className="intro">
        Did the right page make the top three? I checked 36 questions with known answers and 12 outside the
        collection. These tests stop before text generation.
      </p>
      <div className="analysis">
        <div>
          <h2>One more page found</h2>
          <p>
            Plain BM25 ranks passages by their words. Margin adds title matches, adjacent terms and query
            coverage, then keeps one passage per page. Both rank the right paper first on all 36 questions.
            Finding the evidence inside it is harder.
          </p>
          <p>
            The gate tries to avoid unsupported answers. It blocked {m.context.blocked} of {m.negative}{" "}
            unsupported questions but also hid two good results. Four unsupported questions still passed.
          </p>
          <a className="textLink" href={repo + "/blob/main/evaluation/datasets/paper_search.json"}>
            Inspect the labels <ArrowUpRight />
          </a>
        </div>
        <table>
          <thead>
            <tr>
              <th>Measure</th>
              <th>BM25</th>
              <th>Margin</th>
            </tr>
          </thead>
          <tbody>
            {items.map(([k, name]) => (
              <tr key={k}>
                <td>{name}</td>
                {[m.bm25, m.context].map((v, i) => (
                  <td key={i}>
                    {v[k]}
                    <small> / {k === "blocked" ? m.negative : m.answerable}</small>
                  </td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <div className="split">
        <h2>Inspect a question</h2>
        <select aria-label="Filter questions" value={f} onChange={(e) => setF(+e.target.value)}>
          {filters.map((s, i) => (
            <option key={s} value={i}>
              {s}
            </option>
          ))}
        </select>
      </div>
      <p className="sub">
        Select a row to rerun search without a model. Ranks refer to the labeled page before the gate.
      </p>
      <div className="rows">
        {rows.map((r) => (
          <button key={r.id} onClick={() => run(r.question)}>
            <span className="id">{r.id}</span>
            <span>{r.question}</span>
            <span
              className={(!r.file ? r.context.pass : !r.context.pageRank || !r.context.pass) ? "warning" : ""}
            >
              {!r.file
                ? r.context.pass
                  ? "Passed gate"
                  : "Blocked"
                : !r.context.pass
                  ? "False refusal"
                  : r.context.pageRank
                    ? "Rank " + r.context.pageRank
                    : "Page missed"}
            </span>
            <ArrowRight />
          </button>
        ))}
      </div>
      <p className="footnote">
        Synthetic questions, three per paper plus six related and six unrelated negatives. Page labels can
        miss alternative support. This small single-document test does not measure the Python API, factual
        accuracy or a hallucination rate.
      </p>
    </section>
  );
}
