// Phone frame for the simulated device. Idea adapted from the owner's Alodi project
// (pre-existing asset: alodi/web/src/components/demo/phone.tsx), rebuilt for this palette.
export function Phone({ time = "09:00", children }: { time?: string; children: React.ReactNode }) {
  return (
    <div className="relative mx-auto h-[600px] w-[300px] shrink-0 rounded-[46px] border border-line bg-[#05070a] p-[9px] shadow-[0_40px_80px_-40px_rgba(0,0,0,0.9)]">
      <div className="relative h-full w-full overflow-hidden rounded-[38px] bg-gradient-to-b from-[#1a2333] via-[#121821] to-[#0b0f14]">
        <div className="absolute inset-x-0 top-0 z-20 flex h-11 items-center justify-between px-7 text-[12px] font-semibold text-ink">
          <span className="tabular-nums">{time}</span>
          <span className="absolute left-1/2 top-2.5 h-[24px] w-[88px] -translate-x-1/2 rounded-full bg-[#05070a]" />
          <span className="flex items-center gap-1 text-[10px]">
            5G
            <span className="inline-block h-[9px] w-[18px] rounded-[3px] border border-current p-[1px]">
              <span className="block h-full w-3/4 rounded-[1px] bg-current" />
            </span>
          </span>
        </div>
        <div className="absolute inset-0 pt-11">{children}</div>
      </div>
    </div>
  );
}
