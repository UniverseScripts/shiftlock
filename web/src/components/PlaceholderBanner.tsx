export function PlaceholderBanner({ show }: { show?: boolean }) {
    if (!show) return null;
    return (
        <div role="alert" className="border-b border-[#e7a2ab] bg-[#ffe1e5] py-2.5 text-sm text-red">
            <p className="concourse text-center leading-relaxed">
                <strong className="font-mono tracking-wide">PLACEHOLDER DATA</strong> — not a real run.{" "}
                Replace <code className="text-[0.92em]">src/data/recording.json</code> with a real recording.
            </p>
        </div>
    );
}
