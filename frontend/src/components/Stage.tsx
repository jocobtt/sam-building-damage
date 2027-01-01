import { useEffect, useRef, useState } from "react";
import type { DragEvent, PointerEvent, ReactNode } from "react";
import type { Box, Detection, DrawMode } from "../types";

interface Props {
  photo: string | null; // the image shown (the after image in before/after mode)
  before: string | null; // the before image, wiped against `photo`
  wipe: number; // 0-100: how much of the before image shows
  size: { width: number; height: number } | null;
  overlay: string | null; // the mask or damage colours
  boxes: Detection[];
  showMask: boolean;
  showBoxes: boolean;
  opacity: number;
  hideOverlays: boolean; // Space held: show the original
  drawMode: DrawMode;
  busy: string | null;
  onChoose: () => void;
  onFiles: (files: File[]) => void;
  onPoint: (x: number, y: number) => void; // a click, in image pixels (remove a building, grade one)
  onBox: (box: Box) => void; // a dragged box, in image pixels (add a building)
  focus?: Box | null; // a building to zoom in on and outline
  children?: ReactNode; // sits under the image (the before/after wipe)
}

interface Drag {
  start: [number, number];
  client: [number, number];
  now: [number, number];
}

/** Zoom that keeps a building where it is in the picture, so nothing outside the image can show. */
export function zoomOn([x0, y0, x1, y1]: Box, { width, height }: { width: number; height: number }) {
  const share = Math.max((x1 - x0) / width, (y1 - y0) / height, 0.001); // of the picture, before zooming
  const scale = Math.min(5, Math.max(1, 0.25 / share));
  return { transform: `scale(${scale})`, transformOrigin: `${(50 * (x0 + x1)) / width}% ${(50 * (y0 + y1)) / height}%` };
}

const round = (v: number) => Math.round(v * 10) / 10;

export function Stage(p: Props) {
  const photo = useRef<HTMLImageElement>(null);
  const draw = useRef<HTMLDivElement>(null);
  const [over, setOver] = useState(false);
  const [drag, setDrag] = useState<Drag | null>(null);

  useEffect(() => {
    if (!drag) return;
    const escape = (e: KeyboardEvent) => e.code === "Escape" && setDrag(null);
    addEventListener("keydown", escape);
    return () => removeEventListener("keydown", escape);
  }, [drag]);

  const toImage = (e: { clientX: number; clientY: number }): [number, number] => {
    const r = photo.current!.getBoundingClientRect();
    const { width, height } = p.size!;
    return [((e.clientX - r.left) * width) / r.width, ((e.clientY - r.top) * height) / r.height];
  };

  const down = (e: PointerEvent<HTMLDivElement>) => {
    if (e.button > 0 || !p.size) return;
    e.preventDefault();
    const point = toImage(e);
    if (p.drawMode === "remove" || p.drawMode === "grade") {
      p.onPoint(point[0], point[1]);
      return;
    }
    e.currentTarget.setPointerCapture(e.pointerId);
    setDrag({ start: point, client: [e.clientX, e.clientY], now: [e.clientX, e.clientY] });
  };
  const move = (e: PointerEvent<HTMLDivElement>) => {
    if (drag) setDrag({ ...drag, now: [e.clientX, e.clientY] });
  };
  const up = (e: PointerEvent<HTMLDivElement>) => {
    if (!drag) return;
    const [x, y] = toImage(e);
    const [sx, sy] = drag.start;
    setDrag(null);
    p.onBox([round(Math.min(x, sx)), round(Math.min(y, sy)), round(Math.max(x, sx)), round(Math.max(y, sy))]);
  };

  const rubber = (() => {
    if (!drag || !draw.current) return null;
    const r = draw.current.getBoundingClientRect();
    return {
      left: Math.min(drag.client[0], drag.now[0]) - r.left,
      top: Math.min(drag.client[1], drag.now[1]) - r.top,
      width: Math.abs(drag.now[0] - drag.client[0]),
      height: Math.abs(drag.now[1] - drag.client[1]),
    };
  })();

  const dragging = (e: DragEvent) => {
    e.preventDefault();
    setOver(e.type !== "dragleave");
  };
  const dropped = (e: DragEvent) => {
    e.preventDefault();
    setOver(false);
    p.onFiles([...e.dataTransfer.files]);
  };

  const compare = p.before !== null;
  const hide = p.hideOverlays ? { visibility: "hidden" as const } : undefined;

  return (
    <div className="stagewrap">
      <div
        className={`stage${over ? " over" : ""}${p.busy ? " working" : ""}${compare ? " has-wipe" : ""}`}
        onDragEnter={dragging}
        onDragOver={dragging}
        onDragLeave={dragging}
        onDrop={dropped}
      >
        {!p.photo && (
          <button className="drop" type="button" onClick={p.onChoose}>
            <strong>Drop an aerial image here</strong>
            <span>or click to choose a file (JPEG, PNG, TIFF; up to 4096 px)</span>
            <span className="muted">Trained on 0.3 m/pixel imagery, so it works best on similar tiles.</span>
          </button>
        )}
        {p.photo && (
          <div className="view" data-testid="view" style={p.focus && p.size ? zoomOn(p.focus, p.size) : undefined}>
            <img ref={photo} className="layer" src={p.photo} alt="The uploaded image" />
            {compare && (
              <img className="before" src={p.before!} alt="The before image" aria-hidden="true" style={{ clipPath: `inset(0 ${100 - p.wipe}% 0 0)` }} />
            )}
            {p.overlay && (
              <img
                className="mask"
                src={p.overlay}
                alt=""
                aria-hidden="true"
                style={{ opacity: p.opacity, display: p.showMask ? "" : "none", ...hide }}
              />
            )}
            {p.size && (
              <svg className="boxes" viewBox={`0 0 ${p.size.width} ${p.size.height}`} preserveAspectRatio="none" aria-hidden="true" style={{ display: p.showBoxes ? "" : "none", ...hide }}>
                {p.boxes.map((d, i) => (
                  <rect key={i} x={d.box[0]} y={d.box[1]} width={d.box[2] - d.box[0]} height={d.box[3] - d.box[1]} />
                ))}
              </svg>
            )}
            {p.size && p.focus && (
              <svg className="boxes focus" data-testid="focus" viewBox={`0 0 ${p.size.width} ${p.size.height}`} preserveAspectRatio="none" aria-hidden="true">
                <rect x={p.focus[0] - 3} y={p.focus[1] - 3} width={p.focus[2] - p.focus[0] + 6} height={p.focus[3] - p.focus[1] + 6} />
              </svg>
            )}
            {p.drawMode !== "none" && (
              <div
                ref={draw}
                className={`draw ${p.drawMode}`}
                aria-hidden="true"
                data-testid="draw-layer"
                onPointerDown={down}
                onPointerMove={move}
                onPointerUp={up}
                onPointerCancel={() => setDrag(null)}
              >
                {rubber && <div className="rubber" style={rubber} />}
              </div>
            )}
          </div>
        )}
        <div className="busy" role="status">
          {p.busy && (
            <div>
              <i />
              <span>{p.busy}</span>
            </div>
          )}
        </div>
      </div>
      {p.children}
    </div>
  );
}
