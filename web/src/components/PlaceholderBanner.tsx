export function PlaceholderBanner({ show }: { show?: boolean }) {
  if (!show) return null;
  return (
    <div role="alert" className="border-b border-red/60 bg-red/15 px-5 py-2 text-center font-mono text-sm font-semibold text-red">
      PLACEHOLDER DATA — not a real run. Replace src/data/recording.json with a real recording.
    </div>
  );
}
