import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import App from "./App";

const INFO = { detector: "building-detector v2", decoder: "sam-buildings v1", sam: "facebook/sam-vit-base", device: "cpu", threshold: 0.6, samples: 2, feedback: "/tmp/feedback", compare: false };
const ANALYSIS = {
  id: "img1", width: 200, height: 200, seconds: 1.5, windows: 1, floor: 0.05,
  detections: [
    { box: [10, 10, 40, 40], score: 0.9 },
    { box: [60, 60, 90, 90], score: 0.7 },
    { box: [120, 120, 150, 150], score: 0.3 },
  ],
};
const EDIT = { count: 1, added: 0, removed: 1, can_undo: true };

type Handler = (url: string, init?: RequestInit) => Response | Promise<Response>;
let calls: Array<{ url: string; init?: RequestInit }> = [];

function json(body: unknown, status = 200) {
  return new Response(JSON.stringify(body), { status, headers: { "Content-Type": "application/json" } });
}

function serve(overrides: Record<string, Handler> = {}) {
  calls = [];
  vi.stubGlobal("fetch", async (url: string, init?: RequestInit) => {
    calls.push({ url, init });
    const key = `${init?.method ?? "GET"} ${url.split("?")[0]}`;
    if (overrides[key]) return overrides[key](url, init);
    if (key === "GET /api/info") return json(INFO);
    if (key === "POST /api/samples/0/analyze") return json(ANALYSIS);
    if (key.includes("/mask.png")) return new Response("png", { headers: { "X-Coverage": "0.25" } });
    return json({ detail: `unexpected ${key}` }, 500);
  });
}

beforeEach(() => {
  URL.createObjectURL = vi.fn(() => "blob:mask");
  URL.revokeObjectURL = vi.fn();
});
afterEach(() => vi.unstubAllGlobals());

async function openSample() {
  render(<App />);
  await userEvent.click(await screen.findByRole("button", { name: "Try sample tile 1" }));
  await screen.findByText("Buildings found");
}

describe("the app", () => {
  it("offers a drop zone, the samples and the models that are loaded", async () => {
    serve();
    render(<App />);
    expect(await screen.findByText("Drop an aerial image here")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Try sample tile 2" })).toBeInTheDocument();
    expect(screen.getByText("building-detector v2")).toBeInTheDocument();
    expect(screen.queryByRole("group", { name: "Mode" })).not.toBeInTheDocument(); // no damage model: no before/after
  });

  it("says so when the server cannot be reached", async () => {
    vi.stubGlobal("fetch", async () => json({ detail: "model not loaded" }, 503));
    render(<App />);
    expect(await screen.findByRole("alert")).toHaveTextContent("model not loaded");
  });

  it("counts the buildings above the confidence and recounts when it moves", async () => {
    serve();
    await openSample();
    const big = document.querySelector(".big")!;
    expect(big).toHaveTextContent("2"); // 0.9 and 0.7 clear 0.6; 0.3 does not
    fireEvent.change(screen.getByLabelText("Confidence threshold"), { target: { value: "0.2" } });
    expect(big).toHaveTextContent("3");
    await userEvent.click(screen.getByRole("button", { name: "Use the model's best" }));
    expect(big).toHaveTextContent("2");
  });

  it("shows how much of the image the mask covers once it arrives", async () => {
    serve();
    await openSample();
    expect(await screen.findByText("25.0% of the image")).toBeInTheDocument();
    expect(screen.getByRole("link", { name: "Outlines (GeoJSON)" })).toHaveAttribute("href", "/api/analyze/img1/buildings.geojson?threshold=0.60");
  });

  it("shows the server's reason when an upload is refused", async () => {
    serve({ "POST /api/analyze": () => json({ detail: "not an image I can read" }, 400) });
    render(<App />);
    await screen.findByText("Drop an aerial image here");
    const input = screen.getByTestId("file");
    await userEvent.upload(input, new File(["x"], "notes.png", { type: "image/png" }));
    expect(await screen.findByRole("alert")).toHaveTextContent("not an image I can read");
    expect(screen.queryByText("Buildings found")).not.toBeInTheDocument();
  });

  it("removes the building under a click, in image pixels, and says what happened", async () => {
    serve({ "POST /api/analyze/img1/reject": () => json({ hit: true, ...EDIT }) });
    await openSample();
    await userEvent.click(screen.getByRole("button", { name: "Remove" }));
    const layer = screen.getByTestId("draw-layer");
    const photo = document.querySelector("img.layer")!;
    photo.getBoundingClientRect = () => ({ left: 0, top: 0, width: 100, height: 100, right: 100, bottom: 100, x: 0, y: 0, toJSON() {} }) as DOMRect; // shown at half size
    fireEvent.pointerDown(layer, { clientX: 25, clientY: 25, button: 0, pointerId: 1 });
    await screen.findByText("Removed. Undo if that was a mistake.");
    const sent = calls.find((c) => c.url.endsWith("/reject"))!;
    expect(JSON.parse(sent.init!.body as string)).toEqual({ threshold: 0.6, x: 50, y: 50 });
    expect(screen.getByText("0 added, 1 removed")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Undo" })).toBeEnabled();
    expect(document.querySelector(".big")).toHaveTextContent("1"); // the edited count, not the detector's
  });

  it("tells you when a click found no building", async () => {
    serve({ "POST /api/analyze/img1/reject": () => json({ hit: false, count: 2, added: 0, removed: 0, can_undo: false }) });
    await openSample();
    await userEvent.click(screen.getByRole("button", { name: "Remove" }));
    const photo = document.querySelector("img.layer")!;
    photo.getBoundingClientRect = () => ({ left: 0, top: 0, width: 200, height: 200, right: 200, bottom: 200, x: 0, y: 0, toJSON() {} }) as DOMRect;
    fireEvent.pointerDown(screen.getByTestId("draw-layer"), { clientX: 5, clientY: 5, button: 0, pointerId: 1 });
    expect(await screen.findByText("No building there. Use Add to draw one.")).toHaveClass("bad");
  });

  it("marks an image as reviewed, and un-marks it when the confidence changes", async () => {
    serve({ "POST /api/analyze/img1/review": () => json({ reviewed: true, images_reviewed: 3, count: 2, added: 0, removed: 0, can_undo: false }) });
    await openSample();
    await userEvent.click(screen.getByRole("button", { name: "Mark this image as reviewed" }));
    expect(await screen.findByText("Saved. 3 images reviewed so far.")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Reviewed ✓" })).toBeDisabled();
    fireEvent.change(screen.getByLabelText("Confidence threshold"), { target: { value: "0.5" } });
    expect(await screen.findByRole("button", { name: "Mark this image as reviewed" })).toBeEnabled();
  });

  it("hides the review button when the server keeps no feedback", async () => {
    serve({ "GET /api/info": () => json({ ...INFO, feedback: null }) });
    await openSample();
    expect(screen.queryByRole("button", { name: /reviewed/ })).not.toBeInTheDocument();
  });
});

describe("before and after", () => {
  const PAIR = { ...INFO, compare: true, pairs: 1, damage: "damage v1" };
  const RESULT = {
    id: "cmp1", seconds: 2, threshold: 0.6, corrected: 0, can_undo: false,
    levels: { "no damage": 5, minor: 3, major: 1, destroyed: 1 },
    change: { unchanged: 8, altered: 1, removed: 1, added: 2 },
  };

  function serveCompare(extra: Record<string, Handler> = {}) {
    serve({
      "GET /api/info": () => json(PAIR),
      "POST /api/pairs/0/before/analyze": () => json({ ...ANALYSIS, id: "b" }),
      "POST /api/pairs/0/after/analyze": () => json({ ...ANALYSIS, id: "a" }),
      "POST /api/compare": () => json(RESULT),
      "GET /api/compare/cmp1/overlay.png": () => new Response("png"),
      ...extra,
    });
  }

  async function openPair() {
    render(<App />);
    await userEvent.click(await screen.findByRole("button", { name: "Before / after" }));
    await userEvent.click(screen.getByRole("button", { name: "Try sample pair 1" }));
    await screen.findByRole("heading", { name: "Damage" });
  }

  it("grades a pair once both images are in and lists the damage with percentages", async () => {
    serveCompare();
    await openPair();
    expect(JSON.parse(calls.find((c) => c.url === "/api/compare")!.init!.body as string)).toEqual({ before: "b", after: "a", threshold: 0.6 });
    expect(screen.getByText("50%")).toBeInTheDocument(); // 5 of 10
    expect(screen.getByText(/10 buildings in the before image\. Footprint: 8 unchanged, 1 altered, 1 gone\. 2 new/)).toBeInTheDocument();
    expect(screen.getByRole("link", { name: "Damage (GeoJSON)" })).toHaveAttribute("href", "/api/compare/cmp1/buildings.geojson");
  });

  it("regrades the building under a click with the chosen grade", async () => {
    serveCompare({
      "POST /api/compare/cmp1/relabel": () => json({ hit: true, level: 3, predicted: 1, ...RESULT, corrected: 1, can_undo: true, levels: { "no damage": 5, minor: 2, major: 1, destroyed: 2 } }),
    });
    await openPair();
    await userEvent.click(screen.getByRole("button", { name: "Destroyed" }));
    expect(screen.getByText('Click a building to grade it "Destroyed".')).toBeInTheDocument();
    const photo = document.querySelector("img.layer")!;
    photo.getBoundingClientRect = () => ({ left: 0, top: 0, width: 200, height: 200, right: 200, bottom: 200, x: 0, y: 0, toJSON() {} }) as DOMRect;
    fireEvent.pointerDown(screen.getByTestId("draw-layer"), { clientX: 20, clientY: 30, button: 0, pointerId: 1 });
    expect(await screen.findByText('Graded "Destroyed" (the classifier said "Minor").')).toBeInTheDocument();
    expect(JSON.parse(calls.find((c) => c.url.endsWith("/relabel"))!.init!.body as string)).toEqual({ x: 20, y: 30, level: 3 });
    expect(screen.getByText("1 regraded")).toBeInTheDocument();
  });

  it("switches to the roofs-and-walls colouring, with its own counts, and refuses fixes there", async () => {
    serveCompare({
      "GET /api/info": () => json({ ...PAIR, structural: "structural v1", structural_view: true }),
      "POST /api/compare": () => json({ ...RESULT, structural: { "no damage": 1, minor: 1, major: 1, destroyed: 7 } }),
      "GET /api/compare/cmp1/overlay.png": () => new Response("png"),
    });
    await openPair();
    const overlay = () => document.querySelector("img.mask")!.getAttribute("src");
    expect(overlay()).toBe("/api/compare/cmp1/overlay.png");
    await userEvent.click(screen.getByRole("button", { name: "Roofs and walls" }));
    expect(overlay()).toBe("/api/compare/cmp1/overlay.png?view=structural");
    expect(screen.getByRole("heading", { name: "Damage to roofs and walls" })).toBeInTheDocument();
    expect(screen.getByText("70%")).toBeInTheDocument(); // 7 of 10 destroyed on the roofs-and-walls counts
    await userEvent.click(screen.getByLabelText("Only damaged or worth checking"));
    expect(overlay()).toBe("/api/compare/cmp1/overlay.png?view=structural&minimum=1");
  });

  it("points out buildings worth checking, in the overall view only", async () => {
    serveCompare({
      "GET /api/info": () => json({ ...PAIR, structural: "structural v1", structural_view: true }),
      "POST /api/compare": () => json({ ...RESULT, worth_checking: 4, structural: { "no damage": 10, minor: 0, major: 0, destroyed: 0 } }),
    });
    await openPair();
    expect(screen.getByTestId("worth-checking")).toHaveTextContent("Worth checking4");
    await userEvent.click(screen.getByRole("button", { name: "Roofs and walls" }));
    expect(screen.queryByTestId("worth-checking")).not.toBeInTheDocument();
  });

  it("updates what is worth checking after a regrade", async () => {
    serveCompare({
      "POST /api/compare": () => json({ ...RESULT, worth_checking: 1 }),
      "POST /api/compare/cmp1/relabel": () => json({ ...RESULT, hit: true, level: 3, predicted: 0, corrected: 1, can_undo: true, worth_checking: 0 }),
    });
    await openPair();
    expect(screen.getByTestId("worth-checking")).toBeInTheDocument();
    await userEvent.click(screen.getByRole("button", { name: "Destroyed" }));
    fireEvent.pointerDown(screen.getByTestId("draw-layer"), { clientX: 20, clientY: 30, button: 0, pointerId: 1 });
    await screen.findByText("1 regraded");
    expect(screen.queryByTestId("worth-checking")).not.toBeInTheDocument();
  });

  it("shows a shifted after image as it was graded, and says it was moved", async () => {
    serveCompare({ "POST /api/compare": () => json({ ...RESULT, alignment: { trusted: true, moved: true, dx: 3, dy: -4, off_edge: 1 } }) });
    await openPair();
    expect(screen.getByText("The after image was 5 px out of line, so it was moved to match. 1 building at the edge fell outside it and was left out.")).toBeInTheDocument();
    expect(document.querySelector("img.layer")).toHaveAttribute("src", "/api/compare/cmp1/after.png");
    expect(document.querySelector("img.before")).toHaveAttribute("src", "/api/pairs/0/before.png");
  });

  it("warns when the two images may not show the same place, and moves nothing", async () => {
    serveCompare({ "POST /api/compare": () => json({ ...RESULT, alignment: { trusted: false, moved: false, dx: 0, dy: 0, off_edge: 0 } }) });
    await openPair();
    expect(screen.getByText(/Couldn't confirm that these two images line up/)).toBeInTheDocument();
    expect(document.querySelector("img.layer")).toHaveAttribute("src", "/api/pairs/0/after.png");
  });

  it("says nothing about images that already line up", async () => {
    serveCompare({ "POST /api/compare": () => json({ ...RESULT, worth_checking: 0, alignment: { trusted: true, moved: false, dx: 0, dy: 0, off_edge: 0 } }) });
    await openPair();
    expect(screen.queryByText(/line up|out of line/)).not.toBeInTheDocument();
    expect(screen.queryByTestId("worth-checking")).not.toBeInTheDocument();
  });

  const BUILDINGS = [
    { box: [10, 10, 40, 40], level: 0, rank: 3, group: 3, worth_checking: false, by_hand: false },
    { box: [60, 60, 70, 70], level: 1, rank: 1, group: 1, worth_checking: false, by_hand: false },
    { box: [120, 120, 150, 150], level: 0, rank: 2, group: 2, worth_checking: true, by_hand: false },
  ];
  const rows = () => screen.getAllByRole("listitem").map((r) => r.textContent);

  it("lists the buildings most likely damaged first, and zooms in on the one clicked", async () => {
    serveCompare({ "POST /api/compare": () => json({ ...RESULT, buildings: BUILDINGS }) });
    await openPair();
    expect(rows()).toEqual(["1Minor", "2No damageworth checking", "3No damage"]);
    const first = screen.getByRole("button", { name: /^1\s*Minor/ });
    await userEvent.click(first);
    expect(screen.getByTestId("view")).toHaveStyle({ transform: "scale(5)", transformOrigin: "32.5% 32.5%" });
    expect(screen.getByTestId("focus").querySelector("rect")).toHaveAttribute("x", "57");
    await userEvent.click(first);
    expect(screen.queryByTestId("focus")).not.toBeInTheDocument();
    await userEvent.click(first);
    fireEvent.keyDown(document.activeElement!, { code: "Space" }); // shows the original, and does not zoom out
    expect(document.querySelector("img.mask")).toHaveStyle({ visibility: "hidden" });
    fireEvent.keyUp(document.activeElement!, { code: "Space" });
    await userEvent.keyboard("{Escape}");
    expect(screen.queryByTestId("focus")).not.toBeInTheDocument();
  });

  it("gives overlapping outlines one line, zooms to all of them, and shows the grade a person set", async () => {
    const pieces = [
      { box: [60, 60, 100, 80], level: 0, rank: 3, group: 1, worth_checking: false, by_hand: false },
      { box: [50, 60, 80, 90], level: 2, rank: 1, group: 1, worth_checking: false, by_hand: false },
      { box: [10, 10, 20, 20], level: 1, rank: 2, group: 2, worth_checking: false, by_hand: false },
    ];
    serveCompare({
      "POST /api/compare": () => json({ ...RESULT, buildings: pieces }),
      "POST /api/compare/cmp1/relabel": () => json({ ...RESULT, hit: true, level: 3, predicted: 0, corrected: 1, can_undo: true, buildings: pieces.map((b) => (b.rank === 3 ? { ...b, level: 3, by_hand: true } : b)) }),
    });
    await openPair();
    expect(rows()).toEqual(["1Major2 outlines", "2Minor"]);
    await userEvent.click(screen.getByRole("button", { name: /^1\s*Major/ }));
    const outline = screen.getByTestId("focus").querySelector("rect")!;
    expect(["x", "y", "width", "height"].map((k) => outline.getAttribute(k))).toEqual(["47", "57", "56", "36"]);
    await userEvent.click(screen.getByRole("button", { name: "Destroyed" }));
    fireEvent.pointerDown(screen.getByTestId("draw-layer"), { clientX: 90, clientY: 70, button: 0, pointerId: 1 });
    await screen.findByText("1 regraded");
    expect(rows()[0]).toBe("1Destroyedset by hand, 2 outlines");
    expect(screen.getByTestId("focus")).toBeInTheDocument();
  });

  it("keeps the order and the zoom when a building is regraded, and grades the one clicked while zoomed", async () => {
    serveCompare({
      "POST /api/compare": () => json({ ...RESULT, buildings: BUILDINGS }),
      "POST /api/compare/cmp1/relabel": () =>
        json({ ...RESULT, hit: true, level: 3, predicted: 1, corrected: 1, can_undo: true, buildings: BUILDINGS.map((b) => (b.rank === 1 ? { ...b, level: 3, by_hand: true } : b)) }),
    });
    await openPair();
    await userEvent.click(screen.getByRole("button", { name: /^1\s*Minor/ }));
    await userEvent.click(screen.getByRole("button", { name: "Destroyed" }));
    const photo = document.querySelector("img.layer")!; // as a browser reports it at 5x: larger, and partly off the stage
    photo.getBoundingClientRect = () => ({ left: -260, top: -260, width: 1000, height: 1000, right: 740, bottom: 740, x: -260, y: -260, toJSON() {} }) as DOMRect;
    fireEvent.pointerDown(screen.getByTestId("draw-layer"), { clientX: 65, clientY: 65, button: 0, pointerId: 1 });
    await screen.findByText("1 regraded");
    expect(JSON.parse(calls.find((c) => c.url.endsWith("/relabel"))!.init!.body as string)).toEqual({ x: 65, y: 65, level: 3 });
    expect(rows()[0]).toBe("1Destroyedset by hand");
    expect(screen.getByTestId("focus")).toBeInTheDocument();
  });

  it("has no list in the roofs-and-walls view, whose grades it does not follow", async () => {
    serveCompare({
      "GET /api/info": () => json({ ...PAIR, structural: "structural v1", structural_view: true }),
      "POST /api/compare": () => json({ ...RESULT, buildings: BUILDINGS, structural: RESULT.levels }),
    });
    await openPair();
    await userEvent.click(screen.getByRole("button", { name: /^1\s*Minor/ }));
    await userEvent.click(screen.getByRole("button", { name: "Roofs and walls" }));
    expect(screen.queryByText("Where to look first")).not.toBeInTheDocument();
    expect(screen.queryByTestId("focus")).not.toBeInTheDocument();
  });

  it("stops grading on Escape", async () => {
    serveCompare();
    await openPair();
    await userEvent.click(screen.getByRole("button", { name: "Major" }));
    expect(screen.getByTestId("draw-layer")).toBeInTheDocument();
    await userEvent.keyboard("{Escape}");
    await waitFor(() => expect(screen.queryByTestId("draw-layer")).not.toBeInTheDocument());
  });
});
