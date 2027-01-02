import type { ReactNode } from "react";
import { api } from "../api";
import { CHECK_COLOR, COLORS, LEVELS, TOOL_HELP, VIEW_HELP } from "../constants";
import type { Alignment, Change, Counts, DamageView, Entry, Info, Mode, Note, Shown, Side, Tool } from "../types";

export function Panel({ title, children, id }: { title?: string; children: ReactNode; id?: string }) {
  return (
    <section id={id}>
      {title && <h2>{title}</h2>}
      {children}
    </section>
  );
}

interface TabsProps<T extends string> {
  label: string;
  value: T;
  options: Array<[T, string]>;
  onChange: (value: T) => void;
}

export function Tabs<T extends string>({ label, value, options, onChange }: TabsProps<T>) {
  return (
    <div className="tabs" role="group" aria-label={label}>
      {options.map(([key, text]) => (
        <button key={key} type="button" aria-pressed={value === key} onClick={() => onChange(key)}>
          {text}
        </button>
      ))}
    </div>
  );
}

function Thumbnails({ count, label, urlFor, picked, onPick }: { count: number; label: string; urlFor: (i: number) => string; picked: number | null; onPick: (i: number) => void }) {
  return (
    <div className="thumbs" role="group" aria-label={`${label}s`}>
      {Array.from({ length: count }, (_, i) => (
        <button key={i} type="button" title={`${label} ${i + 1}`} aria-label={`Try ${label.toLowerCase()} ${i + 1}`} className={picked === i ? "on" : ""} onClick={() => onPick(i)}>
          <img src={urlFor(i)} alt="" loading="lazy" />
        </button>
      ))}
    </div>
  );
}

// ---- where the image comes from ------------------------------------------------------------

interface SourceProps {
  info: Info;
  mode: Mode;
  onMode: (mode: Mode) => void;
  onChoose: (side: Side | null) => void;
  meta: string;
  sample: number | null;
  onSample: (i: number) => void;
  before: Shown | null;
  after: Shown | null;
  pair: number | null;
  onPair: (i: number) => void;
}

export function SourcePanel(p: SourceProps) {
  const state = (s: Shown | null) => (s ? `${s.label} (${s.width} × ${s.height})` : "not chosen");
  return (
    <Panel>
      {p.info.compare && (
        <Tabs label="Mode" value={p.mode} onChange={p.onMode} options={[["single", "One image"], ["compare", "Before / after"]]} />
      )}
      {p.mode === "single" ? (
        <div>
          <h2>Image</h2>
          <div className="row">
            <button className="btn primary" type="button" onClick={() => p.onChoose(null)}>Choose a file…</button>
            <span className="muted">{p.meta}</span>
          </div>
          {!!p.info.samples && <Thumbnails count={p.info.samples} label="Sample tile" urlFor={api.sampleUrl} picked={p.sample} onPick={p.onSample} />}
        </div>
      ) : (
        <div>
          <h2>Two dates, same place</h2>
          {(["before", "after"] as const).map((side) => (
            <div className="slot" key={side}>
              <span className="name">{side === "before" ? "Before" : "After"}</span>
              <span className={`state${p[side] ? " ok" : ""}`}>{state(p[side])}</span>
              <button className="btn" type="button" onClick={() => p.onChoose(side)}>Choose…</button>
            </div>
          ))}
          <p className="muted tight">Both images must be the same size. A shift of up to about 40 px is corrected.</p>
          {!!p.info.pairs && <Thumbnails count={p.info.pairs} label="Sample pair" urlFor={(i) => api.pairUrl(i, "after")} picked={p.pair} onPick={p.onPair} />}
        </div>
      )}
    </Panel>
  );
}

// ---- one image: count and fixes --------------------------------------------------------------

export function ResultsPanel({ count, coverage }: { count: number; coverage: number | null }) {
  return (
    <Panel title="Buildings found">
      <div className="row">
        <span className="big" aria-live="polite">{count.toLocaleString()}</span>
        <span className="muted">{coverage === null ? "" : `${(coverage * 100).toFixed(1)}% of the image`}</span>
      </div>
    </Panel>
  );
}

interface FixProps {
  tool: Tool;
  onTool: (tool: Tool) => void;
  line: string;
  canUndo: boolean;
  onUndo: () => void;
  note: Note;
  feedbackDir: string | null;
  reviewed: boolean;
  count: number;
  reviewNote: string;
  onReview: () => void;
}

export function FixPanel(p: FixProps) {
  return (
    <Panel title="Fix mistakes" id="fix">
      <Tabs label="Editing tool" value={p.tool} onChange={p.onTool} options={[["look", "Look"], ["add", "Add"], ["remove", "Remove"]]} />
      <p className="muted help">{TOOL_HELP[p.tool]}</p>
      <div className="row">
        <span className="muted">{p.line}</span>
        <button className="btn" type="button" disabled={!p.canUndo} onClick={p.onUndo}>Undo</button>
      </div>
      <p className={`muted note${p.note.bad ? " bad" : ""}`} role="status">{p.note.text}</p>
      {p.feedbackDir && (
        <div className="review">
          <button className="btn primary" type="button" disabled={p.reviewed} onClick={p.onReview}>
            {p.reviewed ? "Reviewed ✓" : "Mark this image as reviewed"}
          </button>
          <p className="muted tight">
            {p.reviewed && p.reviewNote
              ? p.reviewNote
              : `Says the ${p.count.toLocaleString()} buildings shown are right, so the finder is scored on them. The image is copied to ${p.feedbackDir} on this computer.`}
          </p>
        </div>
      )}
    </Panel>
  );
}

// ---- before / after: damage and grades -------------------------------------------------------

function countFor(counts: Counts, name: string, index: number): number {
  return counts[name.toLowerCase()] ?? counts[Object.keys(counts)[index]] ?? 0;
}

/** What to tell someone about how the two images line up; nothing when they already did. */
export function alignmentText(fit: Alignment | null): string {
  if (!fit) return "";
  if (!fit.trusted) {
    return "Couldn't confirm that these two images line up. If they show different places, or are turned or scaled differently, don't trust these results.";
  }
  if (!fit.moved) return "";
  const one = fit.off_edge === 1;
  const edge = fit.off_edge ? ` ${fit.off_edge} building${one ? "" : "s"} at the edge fell outside it and ${one ? "was" : "were"} left out.` : "";
  return `The after image was ${Math.round(Math.hypot(fit.dx, fit.dy))} px out of line, so it was moved to match.${edge}`;
}

interface DamageProps {
  counts: Counts;
  view: DamageView;
  change: Change;
  worthChecking: number;
  alignment: Alignment | null;
}

export function DamagePanel({ counts, view, change, worthChecking, alignment }: DamageProps) {
  const total = Object.values(counts).reduce((a, b) => a + b, 0);
  const lined = alignmentText(alignment);
  return (
    <Panel title={view === "structural" ? "Damage to roofs and walls" : "Damage"}>
      <div aria-live="polite">
        {LEVELS.map((name, k) => {
          const n = countFor(counts, name, k);
          return (
            <div className="lvl" key={name}>
              <i style={{ background: COLORS[k] }} />
              <span>{name}</span>
              <b>{n.toLocaleString()}</b>
              <span className="pct">{total ? `${Math.round((100 * n) / total)}%` : ""}</span>
              <span className="bar">
                <b style={{ width: total ? `${(100 * n) / total}%` : "0", background: COLORS[k] }} />
              </span>
            </div>
          );
        })}
      </div>
      {view === "overall" && worthChecking > 0 && (
        <div data-testid="worth-checking">
          <div className="lvl">
            <i style={{ background: CHECK_COLOR }} />
            <span>Worth checking</span>
            <b>{worthChecking.toLocaleString()}</b>
          </div>
          <p className="muted tight">Graded "No damage", but the model was not sure. About 1 in 5 turn out to be damaged; look at them if missing damage matters.</p>
        </div>
      )}
      <p className="muted tight top">
        {total
          ? `${total} buildings in the before image. Footprint: ${change.unchanged} unchanged, ${change.altered} altered, ${change.removed} gone. ${change.added} new in the after image (blue).`
          : "No buildings found in the before image at this confidence."}
      </p>
      {lined && <p className="muted tight top" role="status">{lined}</p>}
    </Panel>
  );
}

const why = ({ shown, outlines }: Entry) =>
  [shown.by_hand ? "set by hand" : shown.worth_checking ? "worth checking" : "", outlines > 1 ? `${outlines} outlines` : ""].filter(Boolean).join(", ");

/** Every building, the most likely to be damaged first: somewhere to start, for a person who cannot look at them all. */
export function RankedPanel({ entries, focus, onPick }: { entries: Entry[]; focus: Entry | null; onPick: (e: Entry | null) => void }) {
  if (!entries.length) return null;
  return (
    <Panel title="Where to look first">
      <p className="muted help">Most likely damaged first. Click one to zoom in on it, and again to zoom out. Damaged buildings can be far down the list.</p>
      {entries.some((e) => e.outlines > 1) && <p className="muted help">Outlines that overlap share a line: usually one building drawn more than once, sometimes neighbours.</p>}
      <ol className="ranked" aria-label="Buildings, most likely damaged first">
        {entries.map((entry) => (
          <li key={entry.box.join()}>
            <button type="button" aria-pressed={entry === focus} onClick={(e) => {
                if (e.detail) e.currentTarget.blur(); // a mouse click: leave Space free to show the original
                onPick(entry === focus ? null : entry);
              }}>
              <span className="pct">{entry.group}</span>
              <i style={{ background: entry.shown.worth_checking ? CHECK_COLOR : COLORS[entry.shown.level] }} />
              <span>{LEVELS[entry.shown.level]}</span>
              <span className="muted">{why(entry)}</span>
            </button>
          </li>
        ))}
      </ol>
    </Panel>
  );
}

interface GradeProps {
  level: number | null;
  onLevel: (level: number | null) => void;
  line: string;
  canUndo: boolean;
  onUndo: () => void;
  note: Note;
  feedbackDir: string | null;
  reviewed: boolean;
  total: number;
  reviewNote: string;
  onReview: () => void;
}

export function GradePanel(p: GradeProps) {
  return (
    <Panel title="Fix grades">
      <p className="muted help">Pick a grade, then click each building that deserves it. Click the grade again to stop.</p>
      <div className="palette" role="group" aria-label="Damage grade to give a building">
        {LEVELS.map((name, k) => (
          <button key={name} type="button" aria-pressed={p.level === k} onClick={() => p.onLevel(p.level === k ? null : k)}>
            <i style={{ background: COLORS[k] }} />
            <span>{name}</span>
          </button>
        ))}
      </div>
      <div className="row">
        <span className="muted">{p.line}</span>
        <button className="btn" type="button" disabled={!p.canUndo} onClick={p.onUndo}>Undo</button>
      </div>
      <p className={`muted note${p.note.bad ? " bad" : ""}`} role="status">{p.note.text}</p>
      {p.feedbackDir && (
        <div className="review">
          <button className="btn primary" type="button" disabled={p.reviewed} onClick={p.onReview}>
            {p.reviewed ? "Reviewed ✓" : "Mark these grades as reviewed"}
          </button>
          <p className="muted tight">
            {p.reviewed && p.reviewNote
              ? p.reviewNote
              : `Says the ${p.total} grades shown are right, so the classifier is scored on them. Both images are copied to ${p.feedbackDir} on this computer.`}
          </p>
        </div>
      )}
    </Panel>
  );
}

// ---- confidence, display, models -------------------------------------------------------------

export function ConfidencePanel({ value, best, onChange }: { value: number; best: number; onChange: (v: number) => void }) {
  return (
    <Panel title="Confidence">
      <div className="row">
        <span className="muted">more buildings</span>
        <span className="muted">fewer, surer</span>
      </div>
      <input type="range" min="0.05" max="0.95" step="0.01" value={value} aria-label="Confidence threshold" onChange={(e) => onChange(parseFloat(e.target.value))} />
      <div className="row">
        <span>{value.toFixed(2)}</span>
        <button className="btn" type="button" onClick={() => onChange(best)}>Use the model's best</button>
      </div>
    </Panel>
  );
}

interface DisplayProps {
  mode: Mode;
  showMask: boolean;
  onShowMask: (v: boolean) => void;
  showBoxes: boolean;
  onShowBoxes: (v: boolean) => void;
  opacity: number;
  onOpacity: (v: number) => void;
  view: DamageView;
  onView: (v: DamageView) => void;
  hasStructural: boolean;
  onlyDamaged: boolean;
  onOnlyDamaged: (v: boolean) => void;
  maskHref: string | null;
  geojsonHref: string | null;
}

export function DisplayPanel(p: DisplayProps) {
  const compare = p.mode === "compare";
  return (
    <Panel title="Display">
      <label className="check">
        <input type="checkbox" checked={p.showMask} onChange={(e) => p.onShowMask(e.target.checked)} />
        <span>{compare ? "Damage colours" : "Building masks"}</span>
      </label>
      {!compare && (
        <label className="check">
          <input type="checkbox" checked={p.showBoxes} onChange={(e) => p.onShowBoxes(e.target.checked)} />
          Detector boxes
        </label>
      )}
      {compare && (
        <div className="viewbox">
          {p.hasStructural && (
            <>
              <Tabs label="What the colours show" value={p.view} onChange={p.onView} options={[["overall", "Overall grade"], ["structural", "Roofs and walls"]]} />
              <p className="muted tight">{VIEW_HELP[p.view]}</p>
            </>
          )}
          <label className="check">
            <input type="checkbox" checked={p.onlyDamaged} onChange={(e) => p.onOnlyDamaged(e.target.checked)} />
            Only damaged or worth checking
          </label>
        </div>
      )}
      <input type="range" min="0.1" max="1" step="0.05" value={p.opacity} aria-label="Mask opacity" onChange={(e) => p.onOpacity(parseFloat(e.target.value))} />
      <p className="muted tight spaced">
        Hold <kbd>Space</kbd> to see the original.
      </p>
      <div className="downloads">
        {!compare && (
          <>
            <a className="btn" href={p.maskHref ?? "#"} download="buildings-mask.png" aria-disabled={p.maskHref === null}>Mask (PNG)</a>
            <a className="btn" href={p.geojsonHref ?? "#"} download="buildings.geojson" aria-disabled={p.geojsonHref === null}>Outlines (GeoJSON)</a>
          </>
        )}
        {compare && <a className="btn" href={p.geojsonHref ?? "#"} download="building-damage.geojson" aria-disabled={p.geojsonHref === null}>Damage (GeoJSON)</a>}
      </div>
    </Panel>
  );
}

export function ModelsPanel({ info }: { info: Info }) {
  const rows: Array<[string, string]> = [["Detector", info.detector], ["Masks", `${info.decoder} on ${info.sam}`]];
  if (info.damage) rows.push(["Damage", info.damage]);
  if (info.structural) rows.push(["Roofs and walls", info.structural]);
  rows.push(["Running on", info.device]);
  return (
    <Panel id="models">
      <div className="models">
        {rows.map(([k, v]) => (
          <div key={k}>
            <b>{k}</b> <span>{v}</span>
          </div>
        ))}
      </div>
    </Panel>
  );
}
