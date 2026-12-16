import { afterEach, describe, expect, it, vi } from "vitest";
import { api } from "./api";

afterEach(() => vi.unstubAllGlobals());

function reply(status: number, body: unknown, headers: Record<string, string> = {}) {
  return new Response(typeof body === "string" ? body : JSON.stringify(body), { status, headers });
}

describe("overlayUrl", () => {
  it("asks only for what differs from the default", () => {
    expect(api.overlayUrl("abc", "overall", false)).toBe("/api/compare/abc/overlay.png");
    expect(api.overlayUrl("abc", "structural", false)).toBe("/api/compare/abc/overlay.png?view=structural");
    expect(api.overlayUrl("abc", "overall", true, 3)).toBe("/api/compare/abc/overlay.png?minimum=1&v=3");
    expect(api.overlayUrl("abc", "structural", true)).toBe("/api/compare/abc/overlay.png?view=structural&minimum=1");
  });
});

describe("requests", () => {
  it("raises the server's own explanation", async () => {
    vi.stubGlobal("fetch", vi.fn(async () => reply(400, { detail: "not an image I can read" })));
    await expect(api.analyzeSample(0)).rejects.toThrow("not an image I can read");
  });

  it("writes out a detail that is not a string, and falls back to the status text", async () => {
    vi.stubGlobal("fetch", vi.fn(async () => reply(422, { detail: [{ msg: "field required" }] })));
    await expect(api.compare("a", "b", 0.5)).rejects.toThrow("field required");
    vi.stubGlobal("fetch", vi.fn(async () => new Response("<html>", { status: 502, statusText: "Bad Gateway" })));
    await expect(api.info()).rejects.toThrow("Bad Gateway");
  });

  it("sends the image as the body with its own content type", async () => {
    const fetcher = vi.fn(async () => reply(200, { id: "x" }));
    vi.stubGlobal("fetch", fetcher);
    const file = new File(["bytes"], "tile.png", { type: "image/png" });
    await api.analyzeFile(file);
    const [url, init] = fetcher.mock.calls[0] as unknown as [string, RequestInit];
    expect(url).toBe("/api/analyze");
    expect(init.body).toBe(file);
    expect(init.headers).toEqual({ "Content-Type": "image/png" });
  });

  it("reads the coverage and the edited count from the mask's headers", async () => {
    const fetcher = vi.fn(async (_url: string) => new Response("png", { status: 200, headers: { "X-Coverage": "0.1234", "X-Count": "7" } }));
    vi.stubGlobal("fetch", fetcher);
    const answer = await api.mask("id1", 0.6);
    expect(answer.coverage).toBeCloseTo(0.1234);
    expect(answer.count).toBe(7);
    expect(fetcher.mock.calls[0][0]).toBe("/api/analyze/id1/mask.png?threshold=0.60");
  });

  it("leaves the count null when the image has not been edited", async () => {
    vi.stubGlobal("fetch", vi.fn(async () => new Response("png", { status: 200, headers: { "X-Coverage": "0.5" } })));
    expect((await api.mask("id1", 0.5)).count).toBeNull();
  });
});
