import type { Stage } from "@/lib/types";

const STAGES: { key: Stage; label: string }[] = [
  { key: "searching", label: "Searching" },
  { key: "reading", label: "Reading pages" },
  { key: "verifying", label: "Verifying" },
  { key: "writing", label: "Writing answer" },
];

export default function Progress({ stage, done, sources, deep = false }: { stage: Stage | null; done: boolean; sources: { url: string; title: string }[]; deep?: boolean }) {
  const at = stage ? STAGES.findIndex((s) => s.key === stage) : -1;
  const pct = done ? 100 : Math.max(5, ((at + 0.5) / STAGES.length) * 100);
  return (
    <div className="rounded-xl border border-slate-200 bg-white p-4" aria-live="polite">
      <div className="h-2 w-full overflow-hidden rounded-full bg-slate-100">
        <div className="h-full rounded-full bg-sky-500 transition-all duration-500" style={{ width: `${pct}%` }} />
      </div>
      <ol className="mt-3 grid grid-cols-4 gap-2 text-xs">
        {STAGES.map((s, i) => (
          <li key={s.key} className={i < at || done ? "text-slate-500" : i === at ? "font-semibold text-sky-700" : "text-slate-300"}>
            {i < at || done ? "✓ " : ""}{s.label}{deep && s.key === "verifying" ? " (deep, ~1–2 min)" : ""}
          </li>
        ))}
      </ol>
      {sources.length > 0 && !done && (
        <ul className="mt-3 space-y-1 text-xs text-slate-500">
          {sources.slice(0, 8).map((s) => (
            <li key={s.url} className="truncate">Read: {s.title || s.url}</li>
          ))}
        </ul>
      )}
    </div>
  );
}
