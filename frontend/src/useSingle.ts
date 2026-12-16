import { useCallback, useEffect, useRef, useState } from "react";
import { api, message } from "./api";
import { MIN_BOX } from "./constants";
import type { Analysis, Box, EditState, Note, Shown, Tool } from "./types";

interface Overlay {
  url: string;
  coverage: number | null;
  count: number | null;
}

const NO_NOTE: Note = { text: "", bad: false };

/** One image: analyse it, show the buildings above a confidence, fix mistakes, mark it reviewed. */
export function useSingle(threshold: number, onError: (text: string) => void) {
  const [image, setImage] = useState<Shown | null>(null);
  const [edit, setEdit] = useState<EditState | null>(null);
  const [reviewed, setReviewed] = useState(false);
  const [reviewNote, setReviewNote] = useState("");
  const [busy, setBusy] = useState<string | null>(null);
  const [tool, setToolState] = useState<Tool>("look");
  const [note, setNote] = useState<Note>(NO_NOTE);
  const [overlay, setOverlay] = useState<Overlay | null>(null);
  const [version, setVersion] = useState(0); // bumped when an edit changes the mask
  const [sample, setSample] = useState<number | null>(null);

  const current = useRef<Shown | null>(null);
  const url = useRef<string | null>(null);
  const immediate = useRef(true);
  current.current = image;

  const show = useCallback((text: string, bad = false) => setNote({ text, bad }), []);

  const setTool = useCallback((next: Tool) => {
    setToolState(next);
    setNote(NO_NOTE);
  }, []);

  // a different confidence is a different set of buildings, so an earlier "reviewed" no longer holds
  useEffect(() => setReviewed(false), [threshold]);

  // The mask for this image at this confidence. Answers to superseded requests are dropped.
  useEffect(() => {
    if (!image) return;
    let live = true;
    const wait = immediate.current ? 0 : 150;
    immediate.current = false;
    const timer = setTimeout(async () => {
      try {
        const answer = await api.mask(image.id, threshold);
        if (!live) return;
        if (url.current) URL.revokeObjectURL(url.current);
        url.current = URL.createObjectURL(answer.blob);
        setOverlay({ url: url.current, coverage: answer.coverage, count: answer.count });
      } catch (error) {
        if (live) onError(message(error));
      }
    }, wait);
    return () => {
      live = false;
      clearTimeout(timer);
    };
  }, [image?.id, threshold, version]);

  useEffect(
    () => () => {
      if (url.current) URL.revokeObjectURL(url.current);
    },
    [],
  );

  const load = useCallback(
    async (fetcher: () => Promise<Analysis>, preview: string, label: string, picked: number | null) => {
      onError("");
      setBusy("Finding buildings…");
      try {
        const analysis = await fetcher();
        immediate.current = true;
        setOverlay(null);
        setEdit(null);
        setReviewed(false);
        setReviewNote("");
        setNote(NO_NOTE);
        setSample(picked);
        setImage({ ...analysis, preview, label });
      } catch (error) {
        onError(message(error));
      } finally {
        setBusy(null);
      }
    },
    [onError],
  );

  const upload = useCallback((file: File) => load(() => api.analyzeFile(file), URL.createObjectURL(file), file.name, null), [load]);
  const pickSample = useCallback((index: number) => load(() => api.analyzeSample(index), api.sampleUrl(index), `sample ${index + 1}`, index), [load]);

  /** Send an edit; resolves to the new state, or null when it failed or the image changed meanwhile. */
  const run = useCallback(
    async (call: (id: string) => Promise<EditState>, working: string, repaint = true) => {
      const target = current.current;
      if (!target) return null;
      setBusy(working);
      try {
        const state = await call(target.id);
        if (current.current?.id !== target.id) return null;
        setEdit(state);
        if (repaint) {
          setReviewed(false);
          immediate.current = true;
          setVersion((v) => v + 1);
        }
        return state;
      } catch (error) {
        show(message(error), true);
        return null;
      } finally {
        setBusy(null);
      }
    },
    [show],
  );

  const removeAt = useCallback(
    async (x: number, y: number) => {
      const state = await run((id) => api.reject(id, threshold, x, y), "Removing…");
      if (state) show(state.hit ? "Removed. Undo if that was a mistake." : "No building there. Use Add to draw one.", !state.hit);
    },
    [run, show, threshold],
  );

  const addBox = useCallback(
    async (box: Box) => {
      if (box[2] - box[0] < MIN_BOX || box[3] - box[1] < MIN_BOX) {
        show("Drag a box around the whole roof.", true);
        return;
      }
      const state = await run((id) => api.add(id, threshold, box), "Drawing the building…");
      if (state) show("Added. Undo if that isn't right.");
    },
    [run, show, threshold],
  );

  const undo = useCallback(async () => {
    const state = await run((id) => api.undo(id, threshold), "Undoing…");
    if (state) show(state.undone ? "Undone." : "Nothing to undo.");
  }, [run, show, threshold]);

  const review = useCallback(async () => {
    const state = await run((id) => api.review(id, threshold), "Saving…", false);
    if (state) {
      setReviewed(true);
      const n = state.images_reviewed ?? 0;
      setReviewNote(`Saved. ${n} image${n === 1 ? "" : "s"} reviewed so far.`);
    }
  }, [run, threshold]);

  const kept = image ? image.detections.filter((d) => d.score >= threshold) : [];
  const edited = !!edit && edit.added + edit.removed > 0;
  const count = edited ? (overlay?.count ?? edit!.count) : kept.length;

  return {
    image, kept, count, edit, edited, overlay, busy, tool, note, reviewed, reviewNote, sample,
    setTool, upload, pickSample, removeAt, addBox, undo, review,
  };
}
