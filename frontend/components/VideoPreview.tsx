"use client";

import { useEffect, useRef } from "react";

interface VideoPreviewProps {
  url: string | null;
  seekToSeconds: number | null;
}

export function VideoPreview({ url, seekToSeconds }: VideoPreviewProps) {
  const videoRef = useRef<HTMLVideoElement>(null);

  useEffect(() => {
    if (videoRef.current && seekToSeconds !== null && Number.isFinite(seekToSeconds)) {
      videoRef.current.currentTime = seekToSeconds;
    }
  }, [seekToSeconds]);

  if (!url) {
    return (
      <div className="flex aspect-video items-center justify-center rounded-lg border border-neutral-800 bg-neutral-950 text-sm text-neutral-500">
        Video preview will appear here
      </div>
    );
  }

  return (
    <video
      ref={videoRef}
      src={url}
      controls
      className="aspect-video w-full rounded-lg bg-black"
    />
  );
}
