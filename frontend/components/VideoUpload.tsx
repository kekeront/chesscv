"use client";

import { useCallback, useRef, useState } from "react";

interface VideoUploadProps {
  onPicked: (file: File) => void;
  disabled?: boolean;
}

export function VideoUpload({ onPicked, disabled }: VideoUploadProps) {
  const inputRef = useRef<HTMLInputElement>(null);
  const [hover, setHover] = useState(false);

  const onDrop = useCallback(
    (event: React.DragEvent<HTMLDivElement>) => {
      event.preventDefault();
      setHover(false);
      if (disabled) return;
      const file = event.dataTransfer.files?.[0];
      if (file && file.type.startsWith("video/")) {
        onPicked(file);
      }
    },
    [onPicked, disabled]
  );

  return (
    <div
      onDragOver={(e) => {
        e.preventDefault();
        if (!disabled) setHover(true);
      }}
      onDragLeave={() => setHover(false)}
      onDrop={onDrop}
      onClick={() => !disabled && inputRef.current?.click()}
      className={[
        "flex h-48 cursor-pointer flex-col items-center justify-center rounded-xl border-2 border-dashed text-center transition-colors",
        disabled
          ? "border-neutral-800 text-neutral-600"
          : hover
            ? "border-emerald-500 bg-emerald-500/5 text-emerald-200"
            : "border-neutral-700 text-neutral-300 hover:border-neutral-500",
      ].join(" ")}
    >
      <input
        ref={inputRef}
        type="file"
        accept="video/mp4,video/quicktime,video/webm,video/x-matroska"
        className="hidden"
        disabled={disabled}
        onChange={(e) => {
          const file = e.target.files?.[0];
          if (file) onPicked(file);
        }}
      />
      <div className="text-base font-medium">
        {disabled ? "Processing video…" : "Drop an MP4 here, or click to browse"}
      </div>
      <div className="mt-1 text-xs text-neutral-500">
        Steady-camera footage of a chessboard. Up to ~60s for a quick demo.
      </div>
    </div>
  );
}
