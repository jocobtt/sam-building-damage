import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { api, message } from "./api";
import { LEVELS } from "./constants";
import type { Analysis, Building, Box, CompareResult, DamageView, Entry, GradeAnswer, Note, Shown, Side } from "./types";

type Sides = { before: Shown | null; after: Shown | null };

const NO_NOTE: Note = { text: "", bad: false };
const EMPTY: Sides = { before: null, after: null };

/** The list of where to look first. A line shows the grade a person set, if any, or else that of the outline most likely to be damaged. */
export function entriesOf(buildings: Building[]): Entry[] {
  const groups = new Map<number, Building[]>();
  for (const b of [...buildings].sort((a, b) => a.rank - b.rank)) groups.set(b.group, [...(groups.get(b.group) ?? []), b]);
  return [...groups].sort(([a], [b]) => a - b).map(([group, members]) => {
    const side = (k: number, pick: (...v: number[]) => number) => pick(...members.map((m) => m.box[k]));
    const box: Box = [side(0, Math.min), side(1, Math.min), side(2, Math.max), side(3, Math.max)];
    return { group, box, outlines: members.length, shown: members.find((m) => m.by_hand) ?? members[0] };
  });
}

const keyOf = (e: Entry) => e.box.join();

/** Two dates of the same place: analyse both, grade each building's damage, fix grades, mark them reviewed. */
export function useCompare(threshold: number, onError: (text: string) => void) {
  const [sides, setSides] = useState<Sides>(EMPTY);
  const [result, setResult] = useState<CompareResult | null>(null);
  const [busy, setBusy] = useState<string | null>(null);
  const [view, setViewState] = useState<DamageView>("overall");
  const [onlyDamaged, setOnlyDamaged] = useState(false);
  const [gradeLevel, setGradeLevel] = useState<number | null>(null);
  const [note, setNote] = useState<Note>(NO_NOTE);
  const [reviewed, setReviewed] = useState(false);
  const [reviewNote, setReviewNote] = useState("");
  const [version, setVersion] = useState(0); // bumped when a regrade changes the overlay
  const [pair, setPair] = useState<number | null>(null);
  const [picked, setPicked] = useState<string | null>(null); // the entry chosen from the list, by its box

  const held = useRef<Sides>(EMPTY); // the sides as they are now, for loads that follow one another
  const latest = useRef<CompareResult | null>(null);
  const sequence = useRef(0);
  const immediate = useRef(true);
  latest.current = result;

  const commit = (next: Sides) => {
    held.current = next;
    setSides(next);
  };

  const loadSide = useCallback(
    async (side: Side, fetcher: () => Promise<Analysis>, preview: string, label: string) => {
      onError("");
      setBusy("Finding buildings…");
      try {
        const analysis = await fetcher();
        immediate.current = true;
        setResult(null);
        setReviewed(false);
        setReviewNote("");
        setNote(NO_NOTE);
        setPicked(null);
        commit({ ...held.current, [side]: { ...analysis, preview, label } });
      } catch (error) {
        onError(message(error));
      } finally {
        setBusy(null);
      }
    },
    [onError],
  );

  const uploadSide = useCallback(
    (side: Side, file: File) => {
      setPair(null);
      return loadSide(side, () => api.analyzeFile(file), URL.createObjectURL(file), file.name);
    },
    [loadSide],
  );

  const pickPair = useCallback(
    async (index: number) => {
      setPair(index);
      commit(EMPTY);
      setResult(null);
      for (const side of ["before", "after"] as const) {
        await loadSide(side, () => api.analyzePair(index, side), api.pairUrl(index, side), `sample pair ${index + 1}`);
      }
    },
    [loadSide],
  );

  /** Files dropped or chosen with no slot named: two are before then after, one fills the first empty slot. */
  const dispatch = useCallback(
    async (files: File[], side: Side | null) => {
      if (!files.length) return;
      if (side) return void (await uploadSide(side, files[0]));
      if (files.length >= 2) {
        commit(EMPTY);
        await uploadSide("before", files[0]);
        await uploadSide("after", files[1]);
      } else {
        const have = held.current;
        await uploadSide(have.before && !have.after ? "after" : "before", files[0]);
      }
    },
    [uploadSide],
  );

  // Grade the pair once both are in, and again (after a pause) when the confidence moves.
  const ready = sides.before && sides.after;
  useEffect(() => {
    if (!sides.before || !sides.after) return;
    const [before, after] = [sides.before.id, sides.after.id];
    const mine = ++sequence.current;
    const wait = immediate.current ? 0 : 350;
    immediate.current = false;
    const timer = setTimeout(async () => {
      onError("");
      setBusy("Comparing…");
      try {
        const answer = await api.compare(before, after, threshold);
        if (mine !== sequence.current) return;
        setResult(answer);
        setReviewed(false);
      } catch (error) {
        if (mine === sequence.current) {
          setResult(null);
          onError(message(error));
        }
      } finally {
        if (mine === sequence.current) setBusy(null);
      }
    }, wait);
    return () => clearTimeout(timer);
  }, [sides.before?.id, sides.after?.id, threshold]);

  const choose = useCallback((level: number | null) => {
    setGradeLevel(level);
    setNote(level === null ? NO_NOTE : { text: `Click a building to grade it "${LEVELS[level]}".`, bad: false });
  }, []);

  const setView = useCallback(
    (next: DamageView) => {
      setViewState(next);
      if (next !== "overall") choose(null);
    },
    [choose],
  );

  const act = useCallback(
    async (call: (id: string) => Promise<GradeAnswer>, repaint: boolean) => {
      const target = latest.current;
      if (!target) return null;
      setBusy("Saving…");
      try {
        const state = await call(target.id);
        if (latest.current?.id !== target.id) return null;
        setResult((r) => (r && r.id === target.id ? { ...r, levels: state.levels, worth_checking: state.worth_checking, change: state.change, corrected: state.corrected, can_undo: state.can_undo, buildings: state.buildings ?? r.buildings } : r));
        setReviewed(false);
        if (repaint && state.hit !== false) setVersion((v) => v + 1);
        return state;
      } catch (error) {
        setNote({ text: message(error), bad: true });
        return null;
      } finally {
        setBusy(null);
      }
    },
    [],
  );

  const gradeAt = useCallback(
    async (x: number, y: number) => {
      if (gradeLevel === null || !latest.current) return;
      if (view !== "overall") {
        setNote({ text: "Switch to the overall grade to fix grades.", bad: true });
        return;
      }
      const state = await act((id) => api.relabel(id, x, y, gradeLevel), true);
      if (!state) return;
      setNote(
        state.hit
          ? { text: `Graded "${LEVELS[state.level ?? 0]}" (the classifier said "${LEVELS[state.predicted ?? 0]}").`, bad: false }
          : { text: "No building there.", bad: true },
      );
    },
    [act, gradeLevel, view],
  );

  const undo = useCallback(async () => {
    const state = await act((id) => api.undoGrade(id), true);
    if (state) setNote({ text: state.undone ? "Undone." : "Nothing to undo.", bad: false });
  }, [act]);

  const review = useCallback(async () => {
    const state = await act((id) => api.reviewGrades(id), false);
    if (state) {
      setReviewed(true);
      const n = state.pairs_reviewed ?? 0;
      setReviewNote(`Saved. ${n} comparison${n === 1 ? "" : "s"} reviewed so far.`);
    }
  }, [act]);

  // The list follows the overall grade, so the roofs-and-walls view has none.
  const ranked = useMemo(() => (view === "overall" ? entriesOf(result?.buildings ?? []) : []), [result?.buildings, view]);
  const focus = ranked.find((e) => keyOf(e) === picked) ?? null;
  const pickBuilding = useCallback((entry: Entry | null) => setPicked(entry && keyOf(entry)), []);

  // Show the after image as it was graded. The overlay is drawn on the moved image, so the uploaded one would not match it.
  const afterPreview = result?.alignment?.moved ? api.alignedAfterUrl(result.id) : sides.after?.preview ?? null;
  const overlayUrl = result ? api.overlayUrl(result.id, view, onlyDamaged, version) : null;

  return {
    sides, ready: !!ready, result, busy, view, onlyDamaged, gradeLevel, note, reviewed, reviewNote, pair, overlayUrl, afterPreview, ranked, focus,
    uploadSide, pickPair, dispatch, setView, setOnlyDamaged, chooseGrade: choose, gradeAt, undo, review, pickBuilding,
  };
}
