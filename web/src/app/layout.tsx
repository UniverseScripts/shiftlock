import type { Metadata } from "next";
import { B612_Mono, JetBrains_Mono, Public_Sans } from "next/font/google";
import Link from "next/link";
import { Arrow, formatDate } from "@/components/Signage";
import { BOARD_AS_OF } from "@/data/board";
import "./globals.css";

const sans = Public_Sans({ subsets: ["latin"], variable: "--public-sans" });
const mono = B612_Mono({ subsets: ["latin"], weight: ["400", "700"], variable: "--b612-mono" });
// Code font for the editor, terminal and figures: B612 Mono leaves a gap after "." ("gpt-4. 1"); B612 stays on the board and signage.
const code = JetBrains_Mono({ subsets: ["latin"], variable: "--code-mono" });

export const metadata: Metadata = {
    title: "shiftlock · check the replacement model before the old one shuts down",
    description:
        "shiftlock finds the model IDs in your code, flags the ones being retired, and replays your own requests on the replacement to give a go / no-go verdict.",
    icons: { icon: "/shiftlock.svg" },
};

export default function RootLayout({ children }: Readonly<{ children: React.ReactNode }>) {
    return (
        <html lang="en" className={`${sans.variable} ${mono.variable} ${code.variable}`}>
            <body className="flex min-h-screen flex-col">
                <a href="#main" className="skip-link">Skip to content</a>
                {children}
                <footer className="mt-auto border-t border-line">
                    <div className="concourse flex flex-wrap items-center justify-between gap-4 py-7 text-sm text-muted">
                        <div className="space-y-1.5">
                            <p className="font-medium text-ink">
                                Open-source CLI · built at the Codex hackathon,{" "}
                                <time className="whitespace-nowrap" dateTime={BOARD_AS_OF}>{formatDate(BOARD_AS_OF)}</time>
                            </p>
                            <p>shiftlock runs inside ChatGPT as an MCP plugin. The scheduled Dot alert is still a concept.</p>
                        </div>
                        <Link className="sign-link" href="/story#sources">
                            Sources <Arrow />
                        </Link>
                    </div>
                </footer>
            </body>
        </html>
    );
}
