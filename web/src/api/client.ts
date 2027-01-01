import type { ApiResponse } from "./types";

export class ApiError extends Error {
  status: number;
  detail: string;

  constructor(status: number, detail: string) {
    super(detail);
    this.name = "ApiError";
    this.status = status;
    this.detail = detail;
  }
}

async function parseErrorDetail(res: Response): Promise<string> {
  const text = await res.text();
  if (!text) return `请求失败 (${res.status})`;
  try {
    const json = JSON.parse(text) as { detail?: unknown; message?: unknown };
    if (typeof json.detail === "string" && json.detail.trim()) return json.detail;
    if (Array.isArray(json.detail)) {
      return json.detail
        .map((item) => {
          if (item && typeof item === "object" && "msg" in item) {
            return String((item as { msg: unknown }).msg);
          }
          return JSON.stringify(item);
        })
        .join("；");
    }
    if (typeof json.message === "string" && json.message.trim()) return json.message;
  } catch {
    // 非 JSON 响应体直接回退文本
  }
  return text.slice(0, 300);
}

/** 请求直接返回裸 DTO 的接口（如 /api/v1/tasks/*）。 */
export async function requestRaw<T>(url: string, init?: RequestInit): Promise<T> {
  const headers = new Headers(init?.headers);
  if (init?.body && !headers.has("Content-Type")) {
    headers.set("Content-Type", "application/json");
  }
  const res = await fetch(url, { ...init, headers });
  if (!res.ok) {
    throw new ApiError(res.status, await parseErrorDetail(res));
  }
  if (res.status === 204) {
    return undefined as T;
  }
  return (await res.json()) as T;
}

/** 请求统一封装在 ApiResponse<T> 中的业务接口并自动解包 data。 */
export async function requestApi<T>(url: string, init?: RequestInit): Promise<T> {
  const wrapped = await requestRaw<ApiResponse<T>>(url, init);
  if (wrapped.code >= 400) {
    throw new ApiError(wrapped.code, wrapped.message || "业务处理失败");
  }
  if (wrapped.data === null || wrapped.data === undefined) {
    throw new ApiError(500, wrapped.message || "服务端未返回有效数据");
  }
  return wrapped.data;
}

export function buildQueryString(params: Record<string, string | number | boolean | null | undefined>): string {
  const search = new URLSearchParams();
  for (const [key, val] of Object.entries(params)) {
    if (val !== undefined && val !== null && val !== "") {
      search.set(key, String(val));
    }
  }
  const qs = search.toString();
  return qs ? `?${qs}` : "";
}
