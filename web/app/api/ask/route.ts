import { getVercelOidcToken } from "@vercel/oidc";
import { makeHandler } from "@/lib/handler";

export const runtime = "nodejs";
export const maxDuration = 25;
export const POST = makeHandler(() => getVercelOidcToken());
