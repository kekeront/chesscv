import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "Chess Vision",
  description: "Live chess position transcription from video",
};

export default function RootLayout({
  children,
}: {
  children: React.ReactNode;
}) {
  return (
    <html lang="en">
      <body className="min-h-screen antialiased">{children}</body>
    </html>
  );
}
