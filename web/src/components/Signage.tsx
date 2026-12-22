import Image from "next/image";
import Link from "next/link";
import { BOARD_AS_OF } from "@/data/board";

export function formatDate(value: string, month: "short" | "long" = "short", year = true) {
    return new Intl.DateTimeFormat("en-GB", {
        day: "numeric",
        month,
        year: year ? "numeric" : undefined,
        timeZone: "UTC",
    }).format(new Date(value));
}

export function Arrow({ external = false }: { external?: boolean }) {
    return (
        <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor"
            strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
            <path d={external ? "M5 19 19 5M6 5h13v13" : "M3 12h17m-7-7 7 7-7 7"} />
        </svg>
    );
}

export function SiteHeader({ current }: { current: "home" | "story" | "demo" }) {
    return (
        <header className="site-header">
            <nav aria-label="Main" className="concourse flex items-center justify-between gap-3">
                <Link href="/" className="wordmark" aria-current={current === "home" ? "page" : undefined}>
                    <Image src="/shiftlock.svg" alt="" width={28} height={32} unoptimized data-brand-mark="" />
                    shiftlock
                </Link>
                {current === "home" ? (
                    <p className="as-of">
                        <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor"
                            strokeWidth="1.8" strokeLinecap="round" aria-hidden="true">
                            <rect x="3" y="5" width="18" height="16" rx="2" />
                            <path d="M7 3v4m10-4v4M3 10h18" />
                        </svg>
                        Shutdowns as of <time dateTime={BOARD_AS_OF}>{formatDate(BOARD_AS_OF)}</time>
                    </p>
                ) : (
                    <div className="page-links">
                        <Link href="/story" aria-current={current === "story" ? "page" : undefined}>Story</Link>
                        <Link href="/demo" aria-current={current === "demo" ? "page" : undefined}>Live demo</Link>
                    </div>
                )}
                <a href="https://github.com/UniverseScripts/shiftlock" className="sign-link github">
                    GitHub <Arrow external />
                </a>
            </nav>
        </header>
    );
}
