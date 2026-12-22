"use client";

import { useEffect, useRef, useState } from "react";
import styles from "./IntroCurtain.module.css";

/** Plays once per full page load; client-side navigation back to "/" skips it. */
let played = false;

const SNAP = "cubic-bezier(.55,0,.9,.4)";
const MOVE = "cubic-bezier(.65,0,.25,1)";
const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms));

/**
 * Landing intro: a blank canvas covers the page, the padlock snaps shut, an arrow
 * pierces it, the canvas splits open and the padlock flies to the header logo.
 */
export function IntroCurtain() {
    const [show, setShow] = useState(() => !played);
    const top = useRef<HTMLDivElement>(null);
    const bottom = useRef<HTMLDivElement>(null);
    const stage = useRef<HTMLDivElement>(null);
    const inner = useRef<HTMLDivElement>(null);
    const svg = useRef<SVGSVGElement>(null);
    const shackle = useRef<SVGPathElement>(null);
    const cover = useRef<SVGRectElement>(null);
    const arrow = useRef<HTMLDivElement>(null);
    const burst = useRef<HTMLDivElement>(null);

    useEffect(() => {
        if (!show) return;
        played = true;
        const reduce = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
        if (reduce || typeof stage.current?.animate !== "function") {
            setShow(false);
            return;
        }
        const mark = document.querySelector<HTMLElement>("[data-brand-mark]");
        const anims: Animation[] = [];
        let alive = true;
        const play = (el: Element | null, kf: Keyframe[], opts: KeyframeAnimationOptions) => {
            if (!el) return Promise.resolve();
            const a = el.animate(kf, { fill: "both", ...opts });
            anims.push(a);
            return a.finished.then(() => undefined, () => undefined);
        };
        if (mark) mark.style.opacity = "0";

        (async () => {
            // 1. The open padlock appears, then snaps shut.
            void play(inner.current, [{ opacity: 0, transform: "scale(.85)" }, { opacity: 1, transform: "scale(1)" }], { duration: 300, easing: "ease-out" });
            void play(shackle.current, [{ transform: "translateY(-5px) rotate(22deg)" }, { transform: "translateY(0) rotate(0deg)" }], { delay: 550, duration: 220, easing: SNAP });
            void play(svg.current, [{ transform: "scale(1.06)" }, { transform: "scale(1)" }], { delay: 770, duration: 260, easing: "ease-out", fill: "none" });
            // 2. An arrow fires up through it and cuts the Shift arrow out of the body.
            void play(arrow.current, [{ transform: "translate(-50%, calc(50vh + 140px))" }, { transform: "translate(-50%, calc(-50vh - 260px))" }], { delay: 950, duration: 340, easing: "linear" });
            void play(cover.current, [{ opacity: 1 }, { opacity: 0 }], { delay: 1080, duration: 50 });
            void play(burst.current, [{ opacity: 1, transform: "translate(-50%, -50%) scale(.5)" }, { opacity: 0, transform: "translate(-50%, -50%) scale(2.2)" }], { delay: 1100, duration: 450, easing: "ease-out", fill: "forwards" });
            void play(svg.current, [{ transform: "translateX(-6px)" }, { transform: "translateX(4px)" }, { transform: "translateX(0)" }], { delay: 1100, duration: 300, easing: "ease-out", fill: "none" });
            await sleep(1650);
            if (!alive) return;

            // 3. The canvas splits open along the seam; the padlock shrinks onto the header logo.
            const from = stage.current?.getBoundingClientRect();
            const to = mark?.getBoundingClientRect();
            const opening = Promise.all([
                play(top.current, [{ transform: "translateY(0)" }, { transform: "translateY(-101%)" }], { duration: 650, easing: MOVE }),
                play(bottom.current, [{ transform: "translateY(0)" }, { transform: "translateY(101%)" }], { duration: 650, easing: MOVE }),
            ]);
            let moving: Promise<void>;
            if (from && to && to.width > 0) {
                const s = to.width / from.width;
                const dx = to.left - from.left;
                const dy = to.top - from.top + (to.height - from.height * s) / 2;
                moving = play(stage.current, [{ transform: "translate(0, 0) scale(1)" }, { transform: `translate(${dx}px, ${dy}px) scale(${s})` }], { duration: 700, easing: MOVE });
            } else {
                moving = play(stage.current, [{ opacity: 1 }, { opacity: 0 }], { duration: 400 });
            }
            await Promise.all([opening, moving]);
            if (!alive) return;
            if (mark) mark.style.opacity = "";
            setShow(false);
        })();

        return () => {
            alive = false;
            anims.forEach((a) => a.cancel());
            if (mark) mark.style.opacity = "";
        };
    }, [show]);

    if (!show) return null;
    return (
        <div className={styles.intro} aria-hidden="true">
            <div ref={top} className={`${styles.panel} ${styles.top}`} />
            <div ref={bottom} className={`${styles.panel} ${styles.bottom}`} />
            <div ref={arrow} className={styles.arrow}>
                <svg viewBox="0 0 11 40" width="55" height="200">
                    <path d="M0 5.5 5.5 0 11 5.5H8V40H3V5.5z" fill="#ffc20e" />
                </svg>
            </div>
            <div ref={burst} className={styles.burst} />
            <div ref={stage} className={styles.stage}>
                <div ref={inner} className={styles.inner}>
                    <svg ref={svg} viewBox="0 0 32 36" className={styles.lock}>
                        <path ref={shackle} className={styles.shackle} d="M6 15V11a10 10 0 0 1 20 0v4h-4V11a6 6 0 0 0-12 0v4z" />
                        <path d="M1 22v-5a4 4 0 0 1 4-4h22a4 4 0 0 1 4 4v5h-9.5L16 16.5 10.5 22z" />
                        <path d="M1 23.5h8L8 24.5h5V30h6v-5.5h5l-1-1h8V31a4 4 0 0 1-4 4H5a4 4 0 0 1-4-4z" />
                        <rect ref={cover} x="1" y="13" width="30" height="22" rx="4" />
                    </svg>
                </div>
            </div>
        </div>
    );
}
