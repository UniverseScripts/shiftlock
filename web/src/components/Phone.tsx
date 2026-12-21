// Phone frame for the simulated device. Idea adapted from the owner's Alodi project
// (pre-existing asset: alodi/web/src/components/demo/phone.tsx), rebuilt for this palette.
export function Phone({ time = "09:00", children }: { time?: string; children: React.ReactNode }) {
    return (
        <div className="relative mx-auto w-[292px] max-w-full rounded-[44px] border-[3px] border-[#445064] bg-[#111820] p-1.5 shadow-[0_20px_40px_-21px_#13233f73]">
            <div className="relative min-h-[clamp(29rem,62vh,33.375rem)] overflow-hidden rounded-[36px] bg-[linear-gradient(150deg,#eff5fc_0%,#c3d6f3_52%,#8bb0e7_52.2%,#d5e6ff_81%,#ecf4ff_81.2%)] pb-14">
                <div className="relative flex h-11 items-center justify-between px-6 text-xs font-bold text-ink">
                    <span className="tabular-nums">{time}</span>
                    <span className="absolute top-2.5 left-1/2 h-6 w-20 -translate-x-1/2 rounded-full bg-[#111820]" />
                    <span className="flex items-center gap-1 text-[10px]">
                        5G
                        <span className="inline-block h-2.5 w-5 rounded-[3px] border border-current p-px">
                            <span className="block h-full w-3/4 rounded-[1px] bg-current" />
                        </span>
                    </span>
                </div>
                {children}
                <span className="absolute inset-x-0 bottom-2 mx-auto h-1 w-24 rounded-full bg-ink" />
            </div>
        </div>
    );
}
