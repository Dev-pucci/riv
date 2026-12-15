export class ApiError extends Error {
  status: number;
  code?: string;
  problems?: string[];
  constructor(status: number, message: string, code?: string, problems?: string[]) {
    super(message);
    this.status = status;
    this.code = code;
    this.problems = problems;
  }
}

let csrf = "";
let onUnauthorized: () => void = () => {};
export const setCsrf = (t: string) => { csrf = t; };
export const setUnauthorizedHandler = (fn: () => void) => { onUnauthorized = fn; };

function parseError(status: number, body: any): ApiError {
  const d = body?.detail;
  if (typeof d === "string") return new ApiError(status, d);
  if (Array.isArray(d)) return new ApiError(status, d.map((e: any) => `${(e.loc || []).slice(1).join(".")}: ${e.msg}`).join("; "));
  if (d && typeof d === "object") return new ApiError(status, d.message || "Request failed.", d.code, d.problems);
  return new ApiError(status, `Request failed (${status}).`);
}

async function request<T>(method: string, path: string, body?: unknown): Promise<T> {
  const headers: Record<string, string> = {};
  let payload: BodyInit | undefined;
  if (body instanceof FormData) payload = body;
  else if (body !== undefined) { headers["Content-Type"] = "application/json"; payload = JSON.stringify(body); }
  if (method !== "GET") headers["X-CSRF-Token"] = csrf;
  let res: Response;
  try {
    res = await fetch(path, { method, headers, body: payload, credentials: "same-origin" });
  } catch {
    throw new ApiError(0, "Could not reach the RoadAnnotator AI server.");
  }
  let data: any = null;
  try { data = await res.json(); } catch { /* empty body */ }
  if (!res.ok) {
    if (res.status === 401 && !path.startsWith("/api/auth/")) onUnauthorized();
    throw parseError(res.status, data);
  }
  return data as T;
}

export const api = {
  get: <T,>(p: string) => request<T>("GET", p),
  post: <T,>(p: string, b?: unknown) => request<T>("POST", p, b ?? {}),
  put: <T,>(p: string, b: unknown) => request<T>("PUT", p, b),
  del: <T,>(p: string) => request<T>("DELETE", p),
  upload: <T,>(p: string, file: File) => { const f = new FormData(); f.append("file", file); return request<T>("POST", p, f); },
};

export const when = (iso?: string | null) => (iso ? new Date(iso).toLocaleString() : "—");
