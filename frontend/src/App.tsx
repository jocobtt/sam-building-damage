import { useCallback, useEffect, useRef, useState } from "react";
import { api, message } from "./api";
import { ConfidencePanel, DamagePanel, DisplayPanel, FixPanel, GradePanel, ModelsPanel, RankedPanel, ResultsPanel, SourcePanel } from "./components/Panels";
import { Stage } from "./components/Stage";
import type { Info, Mode, Side } from "./types";
import { useCompare } from "./useCompare";
import { useSingle } from "./useSingle";

const FALLBACK_THRESHOLD = 0.6;

export default function App() {
  const [info, setInfo] = useState<Info | null>(null);
  const [error, setError] = useState("");
  const [mode, setMode] = useState<Mode>("single");
  const [best, setBest] = useState(FALLBACK_THRESHOLD);
  const [threshold, setThreshold] = useState(FALLBACK_THRESHOLD);
  const [showMask, setShowMask] = useState(true);
  const [showBoxes, setShowBoxes] = useState(false);
  const [opacity, setOpacity] = useState(0.55);
  const [wipe, setWipe] = useState(50);
  const [original, setOriginal] = useState(false); // Space held: show the image without the overlays

  const single = useSingle(threshold, setError);
  const compare = useCompare(threshold, setError);

  const file = useRef<HTMLInputElement>(null);
  const side = useRef<Side | null>(null);

  useEffect(() => {
    api.info().then(
      (loaded) => {
        setInfo(loaded);
        if (loaded.threshold) {
          const t = parseFloat(String(loaded.threshold));
          setBest(t);
          setThreshold(t);
        }
      },
      (failure) => setError(message(failure)),
    );
  }, []);

  useEffect(() => {
    const typing = (e: KeyboardEvent) => e.target instanceof HTMLElement && ["BUTTON", "INPUT"].includes(e.target.tagName);
    const down = (e: KeyboardEvent) => {
      if (e.code === "Space" && !typing(e)) {
        e.preventDefault();
        setOriginal(true);
      }
      if (e.code === "Escape" && mode === "compare") {
        compare.chooseGrade(null);
        compare.pickBuilding(null);
      }
    };
    const up = (e: KeyboardEvent) => e.code === "Space" && setOriginal(false);
    addEventListener("keydown", down);
    addEventListener("keyup", up);
    return () => {
      removeEventListener("keydown", down);
      removeEventListener("keyup", up);
    };
  }, [mode, compare.chooseGrade, compare.pickBuilding]);

  const switchMode = useCallback(
    (next: Mode) => {
      setMode(next);
      setError("");
      single.setTool("look");
      compare.chooseGrade(null);
    },
    [single.setTool, compare.chooseGrade],
  );

  const choose = (which: Side | null) => {
    side.current = which;
    file.current?.click();
  };
  const files = (picked: File[]) => {
    if (!picked.length) return;
    if (mode === "single") single.upload(picked[0]);
    else compare.dispatch(picked, side.current);
  };

  if (!info) {
    return (
      <>
        <Header />
        <main>
          <div className="error" role="alert" hidden={!error}>{error}</div>
          {!error && <p className="muted loading">Loading…</p>}
        </main>
      </>
    );
  }

  const isSingle = mode === "single";
  const shown = isSingle ? single.image : compare.sides.after ?? compare.sides.before;
  const result = compare.result;
  const damageCounts = result ? (compare.view === "structural" && result.structural ? result.structural : result.levels) : null;
  const edit = single.edit;
  const gradeTotal = result ? Object.values(result.levels).reduce((a, b) => a + b, 0) : 0;

  return (
    <>
      <Header />
      <main>
        <Stage
          photo={isSingle ? single.image?.preview ?? null : compare.afterPreview ?? shown?.preview ?? null}
          before={!isSingle && compare.ready ? compare.sides.before!.preview : null}
          wipe={wipe}
          size={shown ? { width: shown.width, height: shown.height } : null}
          overlay={isSingle ? single.overlay?.url ?? null : compare.overlayUrl}
          boxes={isSingle ? single.kept : []}
          showMask={showMask}
          showBoxes={isSingle && showBoxes}
          opacity={opacity}
          hideOverlays={original}
          drawMode={isSingle ? (single.tool === "look" ? "none" : single.tool) : compare.gradeLevel !== null && result ? "grade" : "none"}
          busy={isSingle ? single.busy : compare.busy}
          focus={isSingle ? null : compare.focus?.box ?? null}
          onChoose={() => choose(null)}
          onFiles={files}
          onPoint={(x, y) => (isSingle ? single.removeAt(x, y) : compare.gradeAt(x, y))}
          onBox={single.addBox}
        >
          {!isSingle && compare.ready && (
            <div className="wipebar">
              <div className="row"><span>Before</span><span>After</span></div>
              <input type="range" min="0" max="100" step="1" value={wipe} aria-label="Before and after wipe: how much of the image shows the before date" onChange={(e) => setWipe(parseInt(e.target.value, 10))} />
            </div>
          )}
        </Stage>

        <aside>
          <div className="error" role="alert" hidden={!error}>{error}</div>

          <SourcePanel
            info={info}
            mode={mode}
            onMode={switchMode}
            onChoose={choose}
            meta={single.image ? `${single.image.width} × ${single.image.height}, ${single.image.seconds}s` : ""}
            sample={single.sample}
            onSample={single.pickSample}
            before={compare.sides.before}
            after={compare.sides.after}
            pair={compare.pair}
            onPair={compare.pickPair}
          />

          {isSingle && single.image && (
            <>
              <ResultsPanel count={single.count} coverage={single.overlay?.coverage ?? null} />
              <FixPanel
                tool={single.tool}
                onTool={single.setTool}
                line={single.edited && edit ? `${edit.added} added, ${edit.removed} removed` : "No changes yet"}
                canUndo={!!edit?.can_undo}
                onUndo={single.undo}
                note={single.note}
                feedbackDir={info.feedback}
                reviewed={single.reviewed}
                count={single.count}
                reviewNote={single.reviewNote}
                onReview={single.review}
              />
            </>
          )}

          {!isSingle && result && damageCounts && (
            <>
              <DamagePanel counts={damageCounts} view={compare.view} change={result.change} worthChecking={result.worth_checking ?? 0} alignment={result.alignment ?? null} />
              <RankedPanel buildings={compare.ranked} focus={compare.focus} onPick={compare.pickBuilding} />
              <GradePanel
                level={compare.gradeLevel}
                onLevel={compare.chooseGrade}
                line={result.corrected ? `${result.corrected} regraded` : "No changes yet"}
                canUndo={result.can_undo}
                onUndo={compare.undo}
                note={compare.note}
                feedbackDir={info.feedback}
                reviewed={compare.reviewed}
                total={gradeTotal}
                reviewNote={compare.reviewNote}
                onReview={compare.review}
              />
            </>
          )}

          {(isSingle ? !!single.image : compare.ready) && <ConfidencePanel value={threshold} best={best} onChange={setThreshold} />}

          {(isSingle ? !!single.image : !!result) && (
            <DisplayPanel
              mode={mode}
              showMask={showMask}
              onShowMask={setShowMask}
              showBoxes={showBoxes}
              onShowBoxes={setShowBoxes}
              opacity={opacity}
              onOpacity={setOpacity}
              view={compare.view}
              onView={compare.setView}
              hasStructural={!!info.structural_view}
              onlyDamaged={compare.onlyDamaged}
              onOnlyDamaged={compare.setOnlyDamaged}
              maskHref={isSingle && single.image && single.overlay ? api.binaryMaskUrl(single.image.id, threshold) : null}
              geojsonHref={isSingle ? (single.image ? api.geojsonUrl(single.image.id, threshold) : null) : result ? api.compareGeojsonUrl(result.id) : null}
            />
          )}

          <ModelsPanel info={info} />
        </aside>
      </main>
      <input ref={file} type="file" accept="image/*" hidden data-testid="file" onChange={(e) => {
        const picked = [...(e.target.files ?? [])];
        e.target.value = "";
        files(picked);
      }} />
    </>
  );
}

function Header() {
  return (
    <header>
      <h1>Building finder</h1>
      <span>A trained detector proposes boxes, SAM draws each building.</span>
    </header>
  );
}
