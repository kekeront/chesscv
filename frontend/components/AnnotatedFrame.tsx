"use client";

import type { Detection } from "@/lib/types";

interface AnnotatedFrameProps {
  annotatedB64: string | null;
  detections: Detection[];
  frameIndex: number | null;
  timestampS: number | null;
}

const PIECE_TYPES: Array<{ label: string; key: string; color: string }> = [
  { label: "Pawn", key: "P", color: "text-cyan-300 border-cyan-400/50" },
  { label: "Knight", key: "N", color: "text-orange-300 border-orange-400/50" },
  { label: "Bishop", key: "B", color: "text-yellow-300 border-yellow-400/50" },
  { label: "Rook", key: "R", color: "text-fuchsia-300 border-fuchsia-400/50" },
  { label: "Queen", key: "Q", color: "text-purple-300 border-purple-400/50" },
  { label: "King", key: "K", color: "text-red-300 border-red-400/50" },
];

export function AnnotatedFrame({
  annotatedB64,
  detections,
  frameIndex,
  timestampS,
}: AnnotatedFrameProps) {
  const counts = countByType(detections);

  return (
    <div className="flex flex-col gap-3">
      <div className="flex items-center justify-between text-sm">
        <span className="font-medium">Validation view</span>
        <span className="text-xs text-neutral-500">
          {frameIndex !== null && timestampS !== null
            ? `frame ${frameIndex} · t=${timestampS.toFixed(2)}s · ${detections.length} boxes`
            : "no frame yet"}
        </span>
      </div>
      <div className="aspect-square w-full overflow-hidden rounded-lg bg-neutral-900 ring-1 ring-neutral-800">
        {annotatedB64 ? (
          <img
            src={`data:image/jpeg;base64,${annotatedB64}`}
            alt="warped board with detection boxes"
            className="h-full w-full object-contain"
          />
        ) : (
          <div className="flex h-full w-full items-center justify-center text-sm text-neutral-500">
            No board detected on this frame.
          </div>
        )}
      </div>
      <div className="grid grid-cols-6 gap-2 text-center text-xs">
        {PIECE_TYPES.map(({ label, key, color }) => {
          const white = counts.get(key) ?? 0;
          const black = counts.get(key.toLowerCase()) ?? 0;
          return (
            <div
              key={key}
              className={`rounded-md border bg-neutral-950 px-2 py-1 ${color}`}
              title={`${label}: ${white} white, ${black} black`}
            >
              <div className="text-[10px] font-medium uppercase tracking-wide">
                {label}
              </div>
              <div className="mt-0.5 font-mono text-sm tabular-nums">
                <span className="text-white">{white}</span>
                <span className="mx-1 text-neutral-600">·</span>
                <span className="text-neutral-400">{black}</span>
              </div>
            </div>
          );
        })}
      </div>
      <div className="text-[10px] text-neutral-500">
        Each cell shows: <span className="text-white">white</span> · <span className="text-neutral-400">black</span> count.
        Border thickness in the image: thick = white piece, thin = black.
      </div>
    </div>
  );
}

function countByType(dets: Detection[]): Map<string, number> {
  const m = new Map<string, number>();
  for (const d of dets) {
    m.set(d.label, (m.get(d.label) ?? 0) + 1);
  }
  return m;
}
