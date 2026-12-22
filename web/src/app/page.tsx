import Link from "next/link";
import { DepartureBoard } from "@/components/DepartureBoard";
import { IntroCurtain } from "@/components/IntroCurtain";
import { Arrow, formatDate, SiteHeader } from "@/components/Signage";
import { SHUTDOWN } from "@/data/facts";
import recording from "@/data/recording.json";
import type { WatchReport } from "@/lib/contract";
import styles from "./page.module.css";

const steps = [
    ["shiftlock scan .", "Lists every model ID with its file and line number."],
    [`shiftlock watch --days ${recording.days}`, "Flags models shutting down soon and links to the official notice."],
    ["shiftlock watch --run", "Replays your test cases on the replacement and gives you a verdict."],
];

function RouteLink({ route, title, children }: { route: "story" | "demo"; title: string; children: React.ReactNode }) {
    return (
        <Link href={`/${route}`} className={styles.route}>
            <span className={styles.symbol}>
                <svg width="26" height="26" viewBox="0 0 24 24" fill="none" stroke="currentColor"
                    strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
                    {route === "story" ? (
                        <path d="M12 6c-3-2-6-2.25-10-1.5v14c4-.75 7-.5 10 1.5 3-2 6-2.25 10-1.5v-14C18 3.75 15 4 12 6v14" />
                    ) : (
                        <path d="m4 6 6 6-6 6m9 0h7" />
                    )}
                </svg>
            </span>
            <span className={styles.routeCopy}>
                <strong>{title}</strong>
                <span className={styles.caption}>{children}</span>
            </span>
            <Arrow />
        </Link>
    );
}

export default function Home() {
    return (
        <>
            <IntroCurtain />
            <SiteHeader current="home" />
            <main id="main" className="concourse">
                <DepartureBoard />
                <div className={styles.intro}>
                    <div>
                        <h1>
                            <span>{SHUTDOWN.model}</span> shuts down on{" "}
                            <time dateTime={SHUTDOWN.date}>{formatDate(SHUTDOWN.date, "long", false)}</time>.{" "}
                            Does your code still work on <span>{SHUTDOWN.replacement}</span>?
                        </h1>
                        <p>
                            shiftlock finds the model IDs in your code, checks their shutdown dates,
                            and replays your own requests on the replacement before you switch.
                        </p>
                    </div>
                    <nav aria-label="Explore shiftlock" className={styles.routes}>
                        <RouteLink route="story" title="Read the story">
                            4-minute walkthrough of a recorded run
                            {(recording as WatchReport).placeholder && " · placeholder data"}
                        </RouteLink>
                        <RouteLink route="demo" title="Run it live">
                            Scan and watch in your browser. Test with live API calls when enabled.
                        </RouteLink>
                    </nav>
                </div>
                <section className={styles.steps} aria-labelledby="how">
                    <h2 id="how">How it works</h2>
                    <ol>
                        {steps.map(([command, result], index) => (
                            <li key={command}>
                                <span className={styles.sequence} aria-hidden="true">{String(index + 1).padStart(2, "0")}</span>
                                <code>{command}</code>
                                <p>{result}</p>
                            </li>
                        ))}
                    </ol>
                </section>
            </main>
        </>
    );
}
