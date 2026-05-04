"use client";

import type { PositionUpdate } from "@/lib/types";

interface PositionTimelineProps {
  updates: PositionUpdate[];
  selectedFrame: number | null;
  onSelect: (update: PositionUpdate) => void;
}

export function PositionTimeline({
  updates,
  selectedFrame,
  onSelect,
}: PositionTimelineProps) {
  if (updates.length === 0) {
    return (
      <div className="rounded-lg border border-neutral-800 bg-neutral-950 p-6 text-center text-sm text-neutral-500">
        No positions yet. Upload a video to begin.
      </div>
    );
  }

  return (
    <div className="rounded-lg border border-neutral-800 bg-neutral-950">
      <div className="border-b border-neutral-800 px-3 py-2 text-xs font-medium uppercase tracking-wide text-neutral-500">
        Position changes ({updates.length})
      </div>
      <ul className="max-h-96 overflow-y-auto divide-y divide-neutral-900">
        {updates.map((u) => {
          const active = u.frame_index === selectedFrame;
          return (
            <li key={u.frame_index}>
              <button
                onClick={() => onSelect(u)}
                className={[
                  "flex w-full items-center justify-between gap-3 px-3 py-2 text-left text-sm",
                  active
                    ? "bg-emerald-500/10 text-emerald-200"
                    : "text-neutral-300 hover:bg-neutral-900",
                ].join(" ")}
              >
                <span className="font-mono text-xs tabular-nums text-neutral-500">
                  t={u.timestamp_s.toFixed(2)}s · f={u.frame_index}
                </span>
                <span className="truncate font-mono text-xs text-neutral-400">
                  {u.fen.split(" ")[0]}
                </span>
              </button>
            </li>
          );
        })}
      </ul>
    </div>
  );
}
