import type { DamageView, Tool } from "./types";

export const LEVELS = ["No damage", "Minor", "Major", "Destroyed"];
export const COLORS = ["#2fbf71", "#f2d43d", "#f28c28", "#e03131"];

/** "No damage", but the model was not sure: the overlay's colour for it (CHECK_COLOR in sam_plat/assess.py). */
export const CHECK_COLOR = "#aede5a";

export const TOOL_HELP: Record<Tool, string> = {
  look: "Choose Add or Remove to correct what the finder got wrong.",
  add: "Drag a box around a building it missed. SAM draws the outline.",
  remove: "Click a building the finder got wrong to take it out.",
};

export const VIEW_HELP: Record<DamageView, string> = {
  overall: "Everything the classifier can see: the building and what is around it (floodwater, debris, burnt ground).",
  structural:
    "Only the roof and walls, with the surroundings hidden. Trained on wind, fire and earthquake damage, so it does not see floodwater: do not rely on it for floods. Fixes are made in the overall view.",
};

/** Smallest box, in image pixels, that counts as drawing around a building. */
export const MIN_BOX = 4;
