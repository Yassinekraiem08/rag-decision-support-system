import { useRef, useState, useEffect } from "react";
import { ArrowUpRight, ChevronLeft, ChevronRight, Expand, X, Highlighter } from "lucide-react";
import type { Match } from "@/lib/search";
import papers from "@/lib/papers.json";
export type Paper = (typeof papers)[number];
export const repo = "https://github.com/Yassinekraiem08/rag-decision-support-system";
export const byKey = (key: string) => papers.find((p) => p.key === key)!;
export const source = (paper: Paper, page: number) =>
  paper.arxiv
    ? "https://arxiv.org/pdf/" + paper.arxiv + "#page=" + page
    : repo + "/blob/main/docs/arxiv/" + encodeURIComponent(paper.file);

export function Reader({
  paper,
  start = 1,
  hit,
  onClose,
}: {
  paper: Paper;
  start?: number;
  hit?: Match;
  onClose?: () => void;
}) {
  const [page, setPage] = useState(start);
  const [show, setShow] = useState(true);
  const [failed, setFailed] = useState(false);
  const dialog = useRef<HTMLDialogElement>(null);
  const pane = useRef<HTMLDivElement>(null);
  const large = useRef<HTMLDivElement>(null);
  const [open, setOpen] = useState(false);
  useEffect(() => {
    if (open || onClose) {
      dialog.current?.showModal();
      const old = document.body.style.overflow;
      document.body.style.overflow = "hidden";
      return () => {
        document.body.style.overflow = old;
      };
    }
  }, [open, onClose]);
  useEffect(() => {
    if (page === hit?.page && hit?.boxes[0]?.[1] > 52 && pane.current) {
      pane.current.scrollTop = (pane.current.scrollHeight * (hit.boxes[0][1] - 22)) / 100;
    }
  }, [hit, page]);
  function move(next: number) {
    setFailed(false);
    setPage(next);
    pane.current?.scrollTo(0, 0);
    large.current?.scrollTo(0, 0);
  }
  function toolbar(max: boolean) {
    return (
      <div className="toolbar">
        <div className="pages">
          <button aria-label="Previous page" disabled={page === 1} onClick={() => move(page - 1)}>
            <ChevronLeft />
          </button>
          <span aria-live="polite">
            {page} <span>/ {paper.pages}</span>
          </span>
          <button aria-label="Next page" disabled={page === paper.pages} onClick={() => move(page + 1)}>
            <ChevronRight />
          </button>
        </div>
        {hit && page !== hit.page && (
          <button className="backpage" onClick={() => move(hit.page)}>
            Cited page
          </button>
        )}
        <div className="tools">
          {hit && page === hit.page && (
            <button
              aria-label="Highlight passage"
              title="Highlight passage"
              aria-pressed={show}
              onClick={() => setShow(!show)}
            >
              <Highlighter />
            </button>
          )}
          <a
            href={source(paper, page)}
            target="_blank"
            rel="noreferrer"
            aria-label="Open original PDF"
            title="Open original PDF"
          >
            <ArrowUpRight />
          </a>
          {max ? (
            <button aria-label="Close reader" onClick={() => dialog.current?.close()}>
              <X />
            </button>
          ) : (
            <button aria-label="Expand page" onClick={() => setOpen(true)}>
              <Expand />
            </button>
          )}
        </div>
      </div>
    );
  }
  function sheet() {
    return failed ? (
      <p className="fallback">
        Preview unavailable. <a href={source(paper, page)}>Open the original paper</a>
      </p>
    ) : (
      <div className="sheet">
        <img
          src={"/pages/" + paper.key + "-" + page + ".webp"}
          alt={paper.title + ", page " + page}
          onError={() => setFailed(true)}
        />
        {show &&
          hit &&
          page === hit.page &&
          hit.boxes.map(([x, y, w, h], i) => (
            <i key={i} style={{ left: x + "%", top: y + "%", width: w + "%", height: h + "%" }} />
          ))}
      </div>
    );
  }
  return (
    <>
      {!onClose && (
        <aside className="viewer" aria-label="Source document">
          {toolbar(false)}
          <div className="scrollpaper" ref={pane} tabIndex={0} role="region" aria-label="Scrollable PDF page">
            {sheet()}
          </div>
        </aside>
      )}
      <dialog
        ref={dialog}
        aria-label="Full page reader"
        onClose={() => {
          setOpen(false);
          onClose?.();
        }}
      >
        {(open || onClose) && (
          <>
            {toolbar(true)}
            <div ref={large} className="large">
              {sheet()}
            </div>
          </>
        )}
      </dialog>
    </>
  );
}
