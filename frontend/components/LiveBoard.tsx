"use client";

import { Chessboard } from "react-chessboard";

interface LiveBoardProps {
  fen: string;
  boardDetected: boolean;
}

export function LiveBoard({ fen, boardDetected }: LiveBoardProps) {
  return (
    <div className="flex flex-col gap-3">
      <div className="flex items-center justify-between text-sm">
        <span className="font-medium">Detected position</span>
        <span
          className={[
            "rounded px-2 py-0.5 text-xs font-medium",
            boardDetected
              ? "bg-emerald-500/20 text-emerald-300"
              : "bg-neutral-800 text-neutral-400",
          ].join(" ")}
        >
          {boardDetected ? "board locked" : "searching for board"}
        </span>
      </div>
      <div className="aspect-square w-full overflow-hidden rounded-lg bg-neutral-900 ring-1 ring-neutral-800">
        <Chessboard
          options={{
            position: fen,
            allowDragging: false,
          }}
        />
      </div>
      <code className="block break-all rounded-md bg-neutral-900 p-2 font-mono text-xs text-neutral-400 ring-1 ring-neutral-800">
        {fen}
      </code>
    </div>
  );
}
