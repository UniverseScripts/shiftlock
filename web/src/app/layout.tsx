import type { Metadata } from "next";
import Link from "next/link";
import "./globals.css";

export const metadata: Metadata = {
  title: "shiftlock · check the replacement model before the old one shuts down",
  description:
    "shiftlock finds the model IDs in your code, flags the ones being retired, and replays your own requests on the replacement to give a go / no-go verdict.",
};

export default function RootLayout({ children }: Readonly<{ children: React.ReactNode }>) {
  return (
    <html lang="en">
      <body className="min-h-screen bg-bg text-ink">
        <header className="sticky top-0 z-40 border-b border-line bg-bg/85 backdrop-blur">
          <nav className="mx-auto flex h-12 max-w-6xl items-center gap-6 px-5 text-sm">
            <Link href="/" className="font-mono font-semibold tracking-tight">
              <span className="text-amber">$</span> shiftlock
            </Link>
            <Link href="/story" className="text-muted hover:text-ink">
              Story
            </Link>
            <Link href="/demo" className="text-muted hover:text-ink">
              Live demo
            </Link>
            <span className="ml-auto hidden font-mono text-xs text-muted sm:inline">Codex hackathon · 2026-12-21</span>
          </nav>
        </header>
        {children}
        <footer className="border-t border-line py-8 text-center text-xs text-muted">
          shiftlock is an open-source CLI ·{" "}
          <a className="underline hover:text-ink" href="https://github.com/UniverseScripts/shiftlock">
            github.com/UniverseScripts/shiftlock
          </a>
        </footer>
      </body>
    </html>
  );
}
