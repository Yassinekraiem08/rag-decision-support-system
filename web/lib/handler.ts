import { answer, type RequestData } from "./answer.ts";
import papers from "./papers.json" with { type: "json" };

const limit = 4096;
const json = (data: unknown, status = 200) =>
  Response.json(data, {
    status,
    headers: { "Cache-Control": "no-store", ...(status === 429 ? { "Retry-After": "60" } : {}) },
  });

async function read(req: Request): Promise<RequestData | null> {
  const reader = req.body?.getReader();
  if (!reader || Number(req.headers.get("content-length")) > limit) return null;
  const input = new Uint8Array(limit);
  let size = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    if (size + value.length > limit) {
      await reader.cancel();
      return null;
    }
    input.set(value, size);
    size += value.length;
  }
  const data = JSON.parse(new TextDecoder("utf-8", { fatal: true }).decode(input.subarray(0, size)));
  if (
    !data ||
    typeof data.question !== "string" ||
    data.question.length > 360 ||
    data.question.trim().length < 3 ||
    !["ai", "example", "search"].includes(data.mode) ||
    (data.within !== undefined && !papers.some((p) => p.key === data.within)) ||
    Object.keys(data).some((key) => !["mode", "question", "within"].includes(key))
  )
    return null;
  return { ...data, question: data.question.trim() };
}

// Keep per-instance quotas small. This is not a global spend limit.
export function makeHandler(getToken: () => Promise<string>) {
  let reset = 0,
    total = 0;
  const limits = new Map<string, number>();
  return async (req: Request) => {
    const origin = req.headers.get("origin");
    const host = req.headers.get("host");
    const loopback = host && /^(localhost|127\.0\.0\.1)(:\d+)?$/.test(host) && origin === "http://" + host;
    if (!origin || (!loopback && origin !== new URL(req.url).origin && origin !== "https://" + host))
      return json({ error: "Ask from the search page." }, 403);
    if (!/^application\/json(?:;|$)/i.test(req.headers.get("content-type") ?? ""))
      return json({ error: "Expected JSON." }, 415);
    const input = await read(req).catch(() => null);
    if (!input) return json({ error: "Enter a question between 3 and 360 characters." }, 400);
    const ip = (
      req.headers.get("x-vercel-forwarded-for") ??
      req.headers.get("x-forwarded-for") ??
      "local"
    ).split(",")[0];
    if (Date.now() >= reset) {
      reset = Date.now() + 60000;
      total = 0;
      limits.clear();
    }
    const key = (input.mode === "ai" ? "ai" : "search") + ip,
      used = limits.get(key) ?? 0;
    if (total >= 150 || used >= (input.mode === "ai" ? 5 : 40))
      return json({ error: "Too many requests. Try again in a minute." }, 429);
    limits.set(key, used + 1);
    total++;
    return json(await answer(input, { getToken, signal: req.signal }));
  };
}
