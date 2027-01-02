// Shapes of what sam_plat/web.py answers with. Kept next to the client, not generated: the API is small.

export type Box = [number, number, number, number];

export interface Detection {
  box: Box;
  score: number;
}

/** POST /api/analyze (and the sample and pair variants). */
export interface Analysis {
  id: string;
  width: number;
  height: number;
  seconds: number;
  windows: number;
  floor: number;
  detections: Detection[];
}

/** An analysed image plus what the page needs to show it. */
export interface Shown extends Analysis {
  preview: string;
  label: string;
}

/** GET /api/info */
export interface Info {
  detector: string;
  decoder: string;
  sam: string;
  damage?: string | null;
  structural?: string | null;
  device: string;
  threshold?: number | string | null;
  samples?: number;
  pairs?: number;
  compare?: boolean;
  structural_view?: boolean;
  feedback: string | null;
  monitor?: string | null;
}

/** What the edit endpoints return (reject, add, undo, review). */
export interface EditState {
  count: number;
  added: number;
  removed: number;
  can_undo: boolean;
  hit?: boolean;
  undone?: boolean;
  reviewed?: boolean;
  images_reviewed?: number;
}

export interface Change {
  unchanged: number;
  altered: number;
  removed: number;
  added: number;
}

/** Counts by grade name: "no damage", "minor", "major", "destroyed". */
export type Counts = Record<string, number>;

/** How the after image lines up with the before one, and what was done about it. */
export interface Alignment {
  trusted: boolean; // false: could not confirm the two show the same place
  moved: boolean; // the after image was shifted to match
  dx: number;
  dy: number;
  off_edge: number; // buildings left out because the shifted image does not cover them
}

/** One graded building of the before image. */
export interface Building {
  box: Box;
  level: number; // the grade shown, hand fixes included
  rank: number; // 1: the one most likely to be damaged
  group: number; // its entry in the list; overlapping outlines, probably of one building, share one
  worth_checking: boolean;
  by_hand: boolean; // a person set its grade
}

/** One line of the list of where to look first. */
export interface Entry {
  group: number;
  box: Box; // around every outline in it
  outlines: number;
  shown: Building; // whose grade the line shows
}

/** POST /api/compare, and the part of every grade answer that changes. */
export interface GradeState {
  levels: Counts;
  structural?: Counts | null;
  worth_checking?: number; // graded "no damage", but not surely
  change: Change;
  corrected: number;
  can_undo: boolean;
  buildings?: Building[];
}

export interface CompareResult extends GradeState {
  id: string;
  seconds: number;
  threshold: number;
  alignment?: Alignment | null;
}

/** POST /api/compare/{id}/relabel | undo | review */
export interface GradeAnswer extends GradeState {
  hit?: boolean;
  level?: number;
  predicted?: number;
  undone?: boolean;
  reviewed?: boolean;
  pairs_reviewed?: number;
}

export interface MaskAnswer {
  blob: Blob;
  coverage: number | null;
  count: number | null;
}

export type Mode = "single" | "compare";
export type Side = "before" | "after";
export type Tool = "look" | "add" | "remove";
export type DamageView = "overall" | "structural";
export type DrawMode = "none" | "add" | "remove" | "grade";

export interface Note {
  text: string;
  bad: boolean;
}
