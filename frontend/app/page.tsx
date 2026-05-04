"use client";

import { useCallback, useEffect, useMemo, useRef, useState } from "react";

import { AnnotatedFrame } from "@/components/AnnotatedFrame";
import { CornerPicker } from "@/components/CornerPicker";
import { LiveBoard } from "@/components/LiveBoard";
import { MoveList } from "@/components/MoveList";
import { PositionTimeline } from "@/components/PositionTimeline";
import { VideoPreview } from "@/components/VideoPreview";
import { VideoUpload } from "@/components/VideoUpload";
import { pgnUrl, subscribePositions, uploadVideo } from "@/lib/api";
import type { MoveRecord, PositionUpdate } from "@/lib/types";

const EMPTY_FEN = "8/8/8/8/8/8/8/8 w - - 0 1";

type StreamState =
  | { kind: "idle" }
  | { kind: "uploading" }
  | { kind: "streaming"; jobId: string }
  | { kind: "done"; jobId: string }
  | { kind: "error"; message: string };

export default function Home() {
  const [streamState, setStreamState] = useState<StreamState>({ kind: "idle" });
  const [updates, setUpdates] = useState<PositionUpdate[]>([]);
  const [latestUpdate, setLatestUpdate] = useState<PositionUpdate | null>(null);
  const [moves, setMoves] = useState<MoveRecord[]>([]);
  const [cornersLocked, setCornersLocked] = useState<boolean>(false);
  // selectedFrame=null means "follow live"; a number means user pinned a frame.
  const [selectedFrame, setSelectedFrame] = useState<number | null>(null);
  const [videoUrl, setVideoUrl] = useState<string | null>(null);
  const [seekTo, setSeekTo] = useState<number | null>(null);
  const unsubRef = useRef<(() => void) | null>(null);

  useEffect(() => {
    return () => {
      unsubRef.current?.();
      if (videoUrl) URL.revokeObjectURL(videoUrl);
    };
  }, [videoUrl]);

  const handlePicked = useCallback(async (file: File) => {
    unsubRef.current?.();
    unsubRef.current = null;
    setUpdates([]);
    setLatestUpdate(null);
    setMoves([]);
    setCornersLocked(false);
    setSelectedFrame(null);
    setSeekTo(null);
    if (videoUrl) URL.revokeObjectURL(videoUrl);
    setVideoUrl(URL.createObjectURL(file));
    setStreamState({ kind: "uploading" });

    try {
      const job = await uploadVideo(file);
      setStreamState({ kind: "streaming", jobId: job.job_id });
      unsubRef.current = subscribePositions(job.job_id, {
        onPosition: (u) => {
          setLatestUpdate(u);
          if (u.new_move) {
            setMoves((prev) => [...prev, u.new_move!]);
          }
          setUpdates((prev) => {
            const last = prev[prev.length - 1];
            if (
              last &&
              last.fen === u.fen &&
              last.board_detected === u.board_detected
            ) {
              return prev;
            }
            return [...prev, u];
          });
        },
        onDone: ({ job_id, error }) => {
          if (error) {
            setStreamState({ kind: "error", message: error });
          } else {
            setStreamState({ kind: "done", jobId: job_id });
          }
        },
        onError: () => {
          setStreamState({
            kind: "error",
            message: "Stream connection error",
          });
        },
      });
    } catch (err) {
      setStreamState({
        kind: "error",
        message: err instanceof Error ? err.message : String(err),
      });
    }
  }, [videoUrl]);

  // The update being displayed: pinned frame if user clicked one, else latest live.
  const currentUpdate: PositionUpdate | null = useMemo(() => {
    if (selectedFrame !== null) {
      const found = updates.find((x) => x.frame_index === selectedFrame);
      if (found) return found;
    }
    return latestUpdate;
  }, [selectedFrame, updates, latestUpdate]);

  // Prefer the legal-move-validated game FEN; fall back to raw detection FEN.
  const currentFen = currentUpdate?.game_fen ?? currentUpdate?.fen ?? EMPTY_FEN;
  const currentBoardDetected = currentUpdate?.board_detected ?? false;

  const currentJobId =
    streamState.kind === "streaming" || streamState.kind === "done"
      ? streamState.jobId
      : null;

  const isBusy =
    streamState.kind === "uploading" || streamState.kind === "streaming";

  return (
    <main className="mx-auto flex max-w-7xl flex-col gap-8 px-6 py-8">
      <header className="flex items-baseline justify-between border-b border-neutral-800 pb-4">
        <div>
          <h1 className="text-2xl font-semibold tracking-tight">Chess Vision</h1>
          <p className="text-sm text-neutral-400">
            Upload an MP4 of a chess game; a custom CNN transcribes positions to FEN as the video plays.
          </p>
        </div>
        <StatusPill state={streamState} count={updates.length} />
      </header>

      <section className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        <div className="flex flex-col gap-4">
          <VideoUpload onPicked={handlePicked} disabled={isBusy} />
          {currentJobId && !cornersLocked && (
            <CornerPicker
              jobId={currentJobId}
              onLocked={() => setCornersLocked(true)}
              onSkip={() => setCornersLocked(true)}
            />
          )}
          <VideoPreview url={videoUrl} seekToSeconds={seekTo} />
          <div className="flex items-center justify-between text-xs text-neutral-500">
            <span>
              {selectedFrame === null
                ? "following live frames"
                : `pinned to frame ${selectedFrame}`}
            </span>
            {selectedFrame !== null && (
              <button
                onClick={() => setSelectedFrame(null)}
                className="rounded bg-neutral-800 px-2 py-1 text-xs text-neutral-200 hover:bg-neutral-700"
              >
                resume live
              </button>
            )}
          </div>
          <PositionTimeline
            updates={updates}
            selectedFrame={selectedFrame}
            onSelect={(u) => {
              setSelectedFrame(u.frame_index);
              setSeekTo(u.timestamp_s);
            }}
          />
        </div>

        <div className="flex flex-col gap-6">
          <LiveBoard fen={currentFen} boardDetected={currentBoardDetected} />
          <div className="flex flex-col gap-2">
            <div className="flex items-center justify-between">
              <span className="text-xs text-neutral-500">
                {moves.length === 0
                  ? "Waiting for legal moves…"
                  : `${moves.length} ${moves.length === 1 ? "move" : "moves"} recorded`}
              </span>
              {currentJobId && moves.length > 0 && (
                <a
                  href={pgnUrl(currentJobId)}
                  download={`${currentJobId}.pgn`}
                  className="rounded bg-emerald-600 px-3 py-1 text-xs font-medium text-white hover:bg-emerald-500"
                >
                  Download PGN
                </a>
              )}
            </div>
            <MoveList moves={moves} />
          </div>
          <AnnotatedFrame
            annotatedB64={currentUpdate?.annotated_b64 ?? null}
            detections={currentUpdate?.detections ?? []}
            frameIndex={currentUpdate?.frame_index ?? null}
            timestampS={currentUpdate?.timestamp_s ?? null}
          />
        </div>
      </section>
    </main>
  );
}

function StatusPill({
  state,
  count,
}: {
  state: StreamState;
  count: number;
}) {
  const [label, klass] = (() => {
    switch (state.kind) {
      case "idle":
        return ["idle", "bg-neutral-800 text-neutral-400"];
      case "uploading":
        return ["uploading…", "bg-amber-500/20 text-amber-300"];
      case "streaming":
        return [`streaming · ${count} positions`, "bg-emerald-500/20 text-emerald-300"];
      case "done":
        return [`done · ${count} positions`, "bg-emerald-500/20 text-emerald-300"];
      case "error":
        return [`error: ${state.message}`, "bg-red-500/20 text-red-300"];
    }
  })();
  return (
    <span className={`rounded-full px-3 py-1 text-xs font-medium ${klass}`}>
      {label}
    </span>
  );
}
