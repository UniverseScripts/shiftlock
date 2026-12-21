import type { CSSProperties } from "react";
import { BOARD, boardStatus, daysLeft } from "@/data/board";
import { formatDate } from "./Signage";
import styles from "./DepartureBoard.module.css";

// Leave the whole value in the accessibility tree. Only the visual copy has moving parts.
function Flaps({ value, slots }: { value: string; slots: number }) {
    return (
        <>
            <span className="sr-only">{value}</span>
            <span aria-hidden="true" className={styles.strip}>
                {Array.from(value.padEnd(slots), (char, i) => (
                    <span key={i} className={styles.flap} style={{ "--i": i } as CSSProperties}>
                        {char}
                    </span>
                ))}
            </span>
        </>
    );
}

export function DepartureBoard() {
    return (
        <section className={styles.board} aria-labelledby="departures">
            <div className={styles.head}>
                <svg viewBox="0 0 36 36" fill="currentColor" aria-hidden="true">
                    <rect width="36" height="36" rx="5" />
                    <path fill="var(--color-board)"
                        d="M5 26h26v2H5zm1-9 1.8-.7L12 18l5-1.9-7.7-7.4 2.9-1L23 14l5.1-1.9c1.6-.6 3.2.1 3.5 1.3.3 1.1-.4 2.2-2 2.8L11 23z" />
                </svg>
                <p id="departures">Model departures</p>
                <span aria-hidden="true" className={styles.vent} />
            </div>
            <table aria-labelledby="departures">
                <thead>
                    <tr>
                        <th scope="col" className={styles.model}>Model</th>
                        <th scope="col" className={styles.operator}>Operator</th>
                        <th scope="col" className={styles.date}>Departs</th>
                        <th scope="col" className={styles.days}>In</th>
                        <th scope="col" className={styles.destination}>Destination</th>
                        <th scope="col" className={styles.status}>Status</th>
                        <th scope="col" className={styles.source}><span className="sr-only">Source</span></th>
                    </tr>
                </thead>
                <tbody>
                    {BOARD.map((row, i) => {
                        const status = boardStatus(row.model);
                        return (
                            <tr key={row.model} style={{ "--row": i } as CSSProperties}>
                                <th scope="row" className={styles.model}>
                                    <Flaps value={row.model} slots={15} />
                                </th>
                                <td className={styles.operator}>
                                    <Flaps value={row.provider} slots={9} />
                                </td>
                                <td className={styles.date}>
                                    <time dateTime={row.shutdownDate}>
                                        <Flaps value={formatDate(row.shutdownDate).toUpperCase()} slots={11} />
                                    </time>
                                </td>
                                <td className={styles.days}>
                                    <Flaps value={`${daysLeft(row.shutdownDate)}d`} slots={3} />
                                </td>
                                <td className={styles.destination}>
                                    <Flaps value={row.replacement} slots={15} />
                                </td>
                                <td className={styles.status}>
                                    <span className={styles.flap} data-status={status}>{status.toUpperCase()}</span>
                                </td>
                                <td className={styles.source}>
                                    <a href={row.source} target="_blank" rel="noreferrer"
                                        aria-label={`${row.provider} source for ${row.model}`}
                                        title={`${row.provider} source · checked ${formatDate(row.checked)}`}>
                                        <svg width="19" height="19" viewBox="0 0 24 24" fill="none"
                                            stroke="currentColor" strokeWidth="1.75" strokeLinecap="round" aria-hidden="true">
                                            <circle cx="12" cy="12" r="9.25" />
                                            <path d="M12 11v5.5" />
                                            <circle cx="12" cy="7.6" r="1.25" stroke="none" fill="currentColor" />
                                        </svg>
                                    </a>
                                </td>
                            </tr>
                        );
                    })}
                </tbody>
            </table>
        </section>
    );
}
