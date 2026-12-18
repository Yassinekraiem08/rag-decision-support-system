"use client";
import { useEffect, useRef, useState } from "react";
import {
  ArrowUpRight,
  ArrowRight,
  BookOpen,
  Check,
  ChevronRight,
  FileText,
  LoaderCircle,
  Search,
  Sparkles,
  X,
  ZoomIn,
} from "lucide-react";
import { examples } from "@/lib/examples";
import type { Answer, RequestData } from "@/lib/answer";
import papers from "@/lib/papers.json";
import { Reader, byKey, repo, type Paper } from "./reader";
import Evaluation from "./evaluation";

const tabs = ["Ask", "Papers", "Evaluation"];
const pages = papers.reduce((s, p) => s + p.pages, 0);
const notices = {
  search: "Select a passage to check the original page. Ask AI to draft an answer using these results.",
  blocked: "The best match is too weak to support an answer. Try a paper title or a more specific question.",
  abstained: "The model didn’t find enough evidence in the retrieved passages to answer this question.",
  invalid: "The model’s response failed the citation or format check. Only the source passages are shown.",
  busy: "The model is busy. You can still read the results or retry in a minute.",
  unavailable: "The free model is unavailable. Here are the retrieved passages instead.",
};
const smallTitle = (p: Paper) => p.title.split(":")[0];
function excerpt(text: string, quote?: string) {
  if (!quote) return text.length > 195 ? text.slice(0, 193).replace(/\s\S*$/, "") + "…" : text;
  const index = text.indexOf(quote);
  return (
    <>
      {index > 42 ? "…" : ""}
      {text.slice(Math.max(0, index - 42), index).replace(/^\S* /, " ")}
      <mark>{quote}</mark>
      {text.slice(index + quote.length, index + quote.length + 47).replace(/ \S*$/, "")}
      {text.length > index + quote.length + 47 ? "…" : ""}
    </>
  );
}

export default function Workspace({ initial }: { initial: Answer }) {
  const [tab, setTab] = useState("Ask");
  const [draft, setDraft] = useState(initial.question);
  const [data, setData] = useState(initial);
  const [scope, setScope] = useState<string>();
  const [selectedQuote, setQuote] = useState<string>();
  const [chosen, setChosen] = useState(0);
  const [active, setActive] = useState<Paper>();
  const [pending, setPending] = useState("");
  const [error, setError] = useState("");
  const [filter, setFilter] = useState("");
  const [revision, refresh] = useState(0);
  const query = useRef<HTMLInputElement>(null);
  const reader = useRef<HTMLDivElement>(null);
  const ongoing = useRef<AbortController | null>(null);
  useEffect(() => {
    function change() {
      setTab(tabs.find((t) => "#" + t.toLowerCase() === window.location.hash) ?? "Ask");
      window.scrollTo(0, 0);
    }
    change();
    window.addEventListener("hashchange", change);
    return () => window.removeEventListener("hashchange", change);
  }, []);
  const { response, hits } = data;
  const hit = hits[chosen];
  const claims = "claims" in response ? response.claims : [];
  const blocked = response.state === "blocked" || response.state === "abstained";
  const visible = papers.filter((p) =>
    (p.title + " " + p.authors + " " + p.topic).toLowerCase().includes(filter.trim().toLowerCase()),
  );
  async function run(mode: RequestData["mode"], value = draft, within: string | undefined = scope) {
    const question = value.trim();
    if (question.length < 3) {
      setError("Enter a question with at least three characters.");
      query.current?.focus();
      return;
    }
    const controller = new AbortController();
    ongoing.current?.abort();
    ongoing.current = controller;
    setPending(mode);
    setDraft(question);
    setError("");
    try {
      const r = await fetch("/api/ask", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ mode, question, within: within || undefined }),
        signal: controller.signal,
      });
      if (!r.ok)
        throw Error(
          r.status === 429
            ? "Too many requests. Try again in a minute."
            : "Search failed. Try a shorter question.",
        );
      const next = (await r.json()) as Answer;
      if (!controller.signal.aborted) {
        const citation =
          "claims" in next.response && next.response.state !== "example" ? next.response.claims[0] : null;
        setChosen(
          citation
            ? Math.max(
                0,
                next.hits.findIndex((h) => h.id === citation.id),
              )
            : 0,
        );
        setQuote(citation?.quote);
        setData(next);
        refresh((v) => v + 1);
      }
    } catch (e) {
      if (!controller.signal.aborted)
        setError(
          e instanceof TypeError
            ? "Couldn’t reach the library. Check your connection and try again."
            : (e as Error).message,
        );
    } finally {
      if (ongoing.current === controller) setPending("");
    }
  }
  function inspect(i: number, quote?: string) {
    setQuote(quote);
    setChosen(i);
    refresh((v) => v + 1);
    if (window.matchMedia("(max-width: 850px)").matches) reader.current?.scrollIntoView({ block: "start" });
  }
  function promptPaper(key: string) {
    setError("");
    setScope(key);
    setDraft("");
    window.location.hash = "ask";
    window.scrollTo(0, 0);
    requestAnimationFrame(() => query.current?.focus());
  }
  return (
    <>
      <header>
        <div className="wrap">
          <a className="logo" href="#ask">
            <svg viewBox="0 0 36 36" aria-hidden="true">
              <path d="M2 6l9 4.5v22L2 28zm11.5 4.5L22.5 3v22l-9 7.5zM25 4l9 4.5v22L25 26z" />
            </svg>
            Margin
          </a>
          <nav aria-label="Workspace">
            {tabs.map((t) => (
              <a key={t} href={"#" + t.toLowerCase()} aria-current={t === tab ? "page" : undefined}>
                {t}
              </a>
            ))}
          </nav>
          <a className="github" href={repo} target="_blank" rel="noreferrer">
            GitHub <ArrowUpRight />
          </a>
        </div>
      </header>
      <main className="wrap">
        {tab === "Ask" ? (
          <>
            <div className="split lead">
              <h1>
                Ask the <em>papers</em>
              </h1>
              <a href="#papers" className="library">
                <BookOpen />
                {papers.length} papers <b>·</b> {pages} pages
              </a>
            </div>
            <form
              onSubmit={(e) => {
                e.preventDefault();
                run("ai");
              }}
            >
              {scope && (
                <div className="scope">
                  Searching {smallTitle(byKey(scope))}{" "}
                  <button type="button" aria-label="Search all papers" onClick={() => setScope(undefined)}>
                    <X />
                  </button>
                </div>
              )}
              <div className="bar">
                <label>
                  <Search />
                  <input
                    aria-label="Research question"
                    ref={query}
                    type="text"
                    maxLength={360}
                    value={draft}
                    onFocus={(e) => e.target.select()}
                    onChange={(e) => setDraft(e.target.value)}
                    placeholder={scope ? "Ask about this paper…" : "What would you like to know?"}
                  />
                </label>
                <button type="button" className="plain" onClick={() => run("search")} disabled={!!pending}>
                  Search only
                </button>
                <button className="ask" disabled={!!pending}>
                  {pending === "ai" ? <LoaderCircle className="spin" /> : <Sparkles />} Ask AI
                </button>
              </div>
              <div className="examples">
                <span>Try</span>
                {examples.map((e) => (
                  <button
                    type="button"
                    key={e.label}
                    aria-pressed={data.question === e.question && data.mode === "example" && !scope}
                    onClick={() => {
                      setScope(undefined);
                      run("example", e.question, "");
                    }}
                  >
                    {e.label}
                  </button>
                ))}
              </div>
              <p className="privacy">
                Ask AI sends your question and passages to NVIDIA through Vercel. Inputs may be logged. Use
                public information only.
              </p>
            </form>
            {error && <p role="alert">{error}</p>}
            {pending ? (
              <div className="loading" role="status">
                <LoaderCircle className="spin" />
                {pending === "ai" ? "Looking for evidence and checking citations…" : "Searching the papers…"}
                <button
                  onClick={() => {
                    ongoing.current?.abort();
                    setPending("");
                  }}
                >
                  Cancel
                </button>
              </div>
            ) : scope && scope !== data.within ? (
              <div className="results">
                <div>
                  <h2>{byKey(scope).title}</h2>
                  <p className="intro">
                    {byKey(scope).authors} · {byKey(scope).pages} pages
                  </p>
                  <p>
                    Search inside this paper or choose an example above to return to the whole collection.
                  </p>
                </div>
                <Reader key={scope} paper={byKey(scope)} />
              </div>
            ) : (
              <div className="results" aria-live="polite">
                <div className="response">
                  {(draft.trim() !== data.question || scope !== data.within) && (
                    <p className="original">
                      Results for “{data.question}”
                      {data.within ? " in " + smallTitle(byKey(data.within)) : ""}
                    </p>
                  )}
                  <div className="split">
                    <h2>
                      {response.state === "excerpt"
                        ? "Source excerpt"
                        : claims.length
                          ? "Answer"
                          : blocked
                            ? "Insufficient evidence"
                            : "Search results"}
                    </h2>
                    {claims.length > 0 && (
                      <span className="badge">
                        {response.state === "example" ? (
                          <>
                            <FileText />
                            Worked example
                          </>
                        ) : (
                          <>
                            <Sparkles />
                            {response.state === "excerpt" ? "Selected by AI" : "AI answer"}
                          </>
                        )}
                      </span>
                    )}
                  </div>
                  {claims.length ? (
                    <div className="prose">
                      {claims.map((c, i) => {
                        const rank = hits.findIndex((h) => h.id === c.id);
                        return (
                          <span key={i}>
                            {response.state === "excerpt" ? "“" + c.text + "”" : c.text}{" "}
                            <button
                              className="cite"
                              onClick={() => inspect(rank, c.quote)}
                              aria-label={"See source " + (rank + 1)}
                            >
                              {rank + 1}
                            </button>{" "}
                          </span>
                        );
                      })}
                    </div>
                  ) : (
                    <p className="prose">{"claims" in response ? null : notices[response.state]}</p>
                  )}
                  {response.state === "excerpt" && (
                    <p className="small">
                      The generated wording failed validation. This quotation comes directly from the paper.
                    </p>
                  )}
                  {response.state === "answered" && (
                    <p className="small">
                      <Check />
                      Citations link to exact excerpts. Check the claims against the page.
                    </p>
                  )}
                  {response.state === "example" && (
                    <p className="small">
                      This example pairs a written answer with retrieved passages. Ask AI runs the model.
                    </p>
                  )}
                  {hits.length > 0 && (
                    <>
                      <div className="split sourceheading">
                        <h3>{blocked ? "Closest matches" : "Source passages"}</h3>
                        <span>
                          {hits.length} {hits.length === 1 ? "page" : "pages"}
                        </span>
                      </div>
                      {hits.map((h, i) => (
                        <button
                          key={h.id}
                          className="hit"
                          onClick={() => inspect(i)}
                          aria-pressed={i === chosen}
                        >
                          <span className="num">{i + 1}</span>
                          <span className="snippet">
                            <strong>
                              {smallTitle(byKey(h.key))} <span>· p. {h.page}</span>
                            </strong>
                            <span>
                              {excerpt(
                                h.text,
                                i === chosen && selectedQuote
                                  ? selectedQuote
                                  : claims.find((c) => c.id === h.id)?.quote,
                              )}
                            </span>
                          </span>
                          <ChevronRight />
                        </button>
                      ))}
                    </>
                  )}
                  <details>
                    <summary>How this result was retrieved</summary>
                    <p>
                      BM25 ranks text passages, with extra weight for titles, phrases and query coverage. The
                      top passage and its title matched {Math.round(data.coverage * 100)}% of the search
                      terms. The gate also requires a distinctive match. Scores are relative, not
                      probabilities.
                    </p>
                    {hits.map((h, i) => (
                      <div key={h.id}>
                        {i + 1}. {h.title} · p. {h.page} · Score {h.score}
                      </div>
                    ))}
                    {data.time > 0 && (
                      <p>
                        Server ranking took {data.time} ms.
                        {"model" in response &&
                          " " +
                            response.model +
                            " took " +
                            response.latencyMs +
                            " ms including price checks and any retry."}
                      </p>
                    )}
                    <a href="#evaluation">
                      Explore evaluation <ArrowRight />
                    </a>
                  </details>
                </div>
                <div className="document" ref={reader}>
                  {hit ? (
                    <>
                      <div className="split docbar">
                        <span>
                          <FileText /> {blocked ? "Closest page" : "Source " + (chosen + 1)}
                        </span>
                        <button onClick={() => promptPaper(hit.key)}>
                          Ask about this paper <ArrowRight />
                        </button>
                      </div>
                      <h3>{hit.title}</h3>
                      <p>
                        {byKey(hit.key).authors} · Page {hit.page}
                      </p>
                      <Reader key={revision} paper={byKey(hit.key)} start={hit.page} hit={hit} />
                      <details>
                        <summary>Read passage as text</summary>
                        <p>{hit.text}</p>
                      </details>
                    </>
                  ) : (
                    <div className="empty">
                      <BookOpen />
                      <h2>No matching passages</h2>
                      <a href="#papers">
                        Browse all papers <ArrowRight />
                      </a>
                    </div>
                  )}
                </div>
              </div>
            )}
          </>
        ) : tab === "Papers" ? (
          <>
            <h1>
              Paper <em>library</em>
            </h1>
            <p className="intro">Browse all 147 pages or limit your next question to one paper.</p>
            <label className="filter">
              <Search />
              <input
                aria-label="Filter library"
                placeholder="Filter by paper, author or subject"
                value={filter}
                onChange={(e) => setFilter(e.target.value)}
              />
            </label>
            <div className="paperlist">
              {visible.map((p) => (
                <article key={p.key}>
                  <button className="cover" aria-label={"Read " + p.title} onClick={() => setActive(p)}>
                    <img loading="lazy" src={"/pages/" + p.key + "-1.webp"} alt="" />
                    <ZoomIn />
                  </button>
                  <div>
                    <span>
                      {p.topic} · {p.pages} pages
                    </span>
                    <h3>{p.title}</h3>
                    <p>{p.authors}</p>
                    <button className="textLink" onClick={() => promptPaper(p.key)}>
                      Ask a question <ArrowRight />
                    </button>
                  </div>
                </article>
              ))}
            </div>
            {!visible.length && (
              <p>
                No papers match your filter. <button onClick={() => setFilter("")}>Clear filter</button>
              </p>
            )}
            {active && <Reader paper={active} onClose={() => setActive(undefined)} />}
          </>
        ) : (
          <Evaluation
            run={(question) => {
              setScope(undefined);
              window.location.hash = "ask";
              run("search", question, "");
            }}
          />
        )}
      </main>
      <footer className="wrap">
        <span>
          Built by <a href="https://github.com/Yassinekraiem08">Yassine Kraiem</a>
        </span>
        <a href={repo + "#readme"}>
          How it works <ArrowUpRight />
        </a>
      </footer>
    </>
  );
}
