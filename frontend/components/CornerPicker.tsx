"use client";

import { useEffect, useRef, useState } from "react";

import { previewUrl, setCorners } from "@/lib/api";

interface CornerPickerProps {
  jobId: string;
  onLocked: () => void;
  onSkip: () => void;
}

const LABELS = ["TL (a8)", "TR (h8)", "BR (h1)", "BL (a1)"] as const;

export function CornerPicker({ jobId, onLocked, onSkip }: CornerPickerProps) {
  const imgRef = useRef<HTMLImageElement | null>(null);
  const [points, setPoints] = useState<Array<[number, number]>>([]);
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [imageSize, setImageSize] = useState<{ w: number; h: number } | null>(null);

  // Re-render once the image has natural dimensions for SVG overlay sizing.
  useEffect(() => {
    const img = imgRef.current;
    if (!img) return;
    const update = () => {
      if (img.naturalWidth > 0) {
        setImageSize({ w: img.naturalWidth, h: img.naturalHeight });
      }
    };
    if (img.complete) update();
    else img.addEventListener("load", update);
    return () => img.removeEventListener("load", update);
  }, []);

  const handleClick = (e: React.MouseEvent<HTMLDivElement>) => {
    if (points.length >= 4 || !imgRef.current) return;
    const rect = imgRef.current.getBoundingClientRect();
    const x = (e.clientX - rect.left) / rect.width;
    const y = (e.clientY - rect.top) / rect.height;
    setPoints((prev) => [...prev, [x, y]]);
  };

  const reset = () => {
    setPoints([]);
    setError(null);
  };

  const submit = async () => {
    if (points.length !== 4) return;
    setSubmitting(true);
    setError(null);
    try {
      await setCorners(jobId, points);
      onLocked();
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <div className="rounded-lg border border-emerald-500/40 bg-neutral-950 p-4">
      <div className="mb-3 flex items-center justify-between">
        <h3 className="text-sm font-medium text-emerald-300">
          Click the four board corners
        </h3>
        <span className="text-xs text-neutral-500">
          {points.length === 4
            ? "✓ ready to lock"
            : `${points.length} / 4 — next: ${LABELS[points.length]}`}
        </span>
      </div>
      <div
        className="relative inline-block w-full cursor-crosshair select-none"
        onClick={handleClick}
      >
        <img
          ref={imgRef}
          src={previewUrl(jobId)}
          alt="First frame — click the 4 board corners"
          className="block w-full rounded"
          draggable={false}
        />
        {imageSize && (
          <svg
            className="pointer-events-none absolute inset-0 h-full w-full"
            viewBox={`0 0 ${imageSize.w} ${imageSize.h}`}
            preserveAspectRatio="none"
          >
            {points.length >= 2 && (
              <polyline
                points={points.map(([x, y]) => `${x * imageSize.w},${y * imageSize.h}`).join(" ")}
                fill={points.length === 4 ? "rgba(16,185,129,0.15)" : "none"}
                stroke="#10b981"
                strokeWidth={3}
              />
            )}
            {points.length === 4 && (
              <line
                x1={points[3][0] * imageSize.w}
                y1={points[3][1] * imageSize.h}
                x2={points[0][0] * imageSize.w}
                y2={points[0][1] * imageSize.h}
                stroke="#10b981"
                strokeWidth={3}
              />
            )}
            {points.map(([x, y], i) => (
              <g key={i}>
                <circle
                  cx={x * imageSize.w}
                  cy={y * imageSize.h}
                  r={9}
                  fill="#10b981"
                  stroke="#022c22"
                  strokeWidth={2}
                />
                <text
                  x={x * imageSize.w + 14}
                  y={y * imageSize.h - 12}
                  fill="#10b981"
                  fontSize={20}
                  fontWeight="bold"
                  paintOrder="stroke"
                  stroke="#022c22"
                  strokeWidth={4}
                >
                  {LABELS[i]}
                </text>
              </g>
            ))}
          </svg>
        )}
      </div>
      {error && <p className="mt-2 text-xs text-red-400">{error}</p>}
      <div className="mt-3 flex items-center gap-2">
        <button
          type="button"
          disabled={points.length !== 4 || submitting}
          onClick={submit}
          className="rounded bg-emerald-600 px-3 py-1 text-xs font-medium text-white hover:bg-emerald-500 disabled:cursor-not-allowed disabled:opacity-40"
        >
          {submitting ? "Locking…" : "Lock board"}
        </button>
        <button
          type="button"
          disabled={submitting}
          onClick={reset}
          className="rounded bg-neutral-800 px-3 py-1 text-xs text-neutral-200 hover:bg-neutral-700"
        >
          Reset
        </button>
        <button
          type="button"
          disabled={submitting}
          onClick={onSkip}
          className="ml-auto rounded px-3 py-1 text-xs text-neutral-400 hover:text-neutral-200"
        >
          Skip — auto-detect
        </button>
      </div>
      <p className="mt-2 text-xs text-neutral-500">
        Click TL → TR → BR → BL. Locked corners override auto-detection for the
        whole video; the camera is steady so a one-time click is enough.
      </p>
    </div>
  );
}
