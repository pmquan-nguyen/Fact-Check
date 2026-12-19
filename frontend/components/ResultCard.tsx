"use client";
import { useState } from "react";
import { sendFeedback } from "@/lib/api";
import type { Citation, Result } from "@/lib/types";

const BADGE = {
  TRUE: { label: "True", cls: "bg-emerald-600 text-white" },
  FALSE: { label: "False", cls: "bg-rose-600 text-white" },
  NOT_GIVEN: { label: "Not Given", cls: "bg-slate-500 text-white" },
};
const WHY: Record<string, string> = {
  no_decisive_evidence: "No decisive evidence was found.",
  sources_disagree: "The sources disagree, so both sides are cited.",
};

function pct(x: number) {
  return `${Math.round(x * 100)}%`;
}

function Explanation({ text, onCite }: { text: string; onCite: (n: number) => void }) {
  const parts = text.split(/(\[\d+\])/g);
  return (
    <p className="leading-relaxed">
      {parts.map((p, i) => {
        const m = p.match(/^\[(\d+)\]$/);
        if (!m) return <span key={i}>{p}</span>;
        const n = Number(m[1]);
        return (
          <a key={i} href={`#cite-${n}`} onClick={() => onCite(n)} className="align-super text-xs font-semibold text-sky-700 hover:underline">
            [{n}]
          </a>
        );
      })}
    </p>
  );
}

function CitationItem({ c, open, toggle }: { c: Citation; open: boolean; toggle: () => void }) {
  const supports = c.stance === "SUPPORTS";
  return (
    <li id={`cite-${c.n}`} className="rounded-lg border border-slate-200 p-3">
      <button onClick={toggle} className="flex w-full items-start gap-3 text-left" aria-expanded={open}>
        <span className="mt-0.5 shrink-0 rounded bg-slate-100 px-1.5 text-xs font-semibold text-slate-700">[{c.n}]</span>
        <span className="min-w-0 flex-1">
          <span className="block truncate font-medium">{c.title}</span>
          <span className="text-xs text-slate-500">
            {c.domain} · {c.published === "unknown" ? "date unknown" : c.published}
          </span>
        </span>
        <span className={`shrink-0 rounded px-1.5 py-0.5 text-xs font-medium ${supports ? "bg-emerald-50 text-emerald-700" : "bg-rose-50 text-rose-700"}`}>
          {supports ? "Supports" : "Contradicts"} · {pct(c.weight)}
        </span>
      </button>
      {open && (
        <div className="mt-3 space-y-2 pl-9 text-sm">
          <blockquote className="border-l-2 border-amber-300 pl-3"><mark>{c.evidence}</mark></blockquote>
          <p className="text-xs text-slate-500">
            Verifier S {pct(c.scores.S)} · R {pct(c.scores.R)} · NEI {pct(c.scores.N)} · relevance {pct(c.relevance)} · retrieved {c.retrieved_at}
          </p>
          <a href={c.url} target="_blank" rel="noopener noreferrer" className="text-xs font-medium text-sky-700 hover:underline">
            Open page ↗
          </a>
        </div>
      )}
    </li>
  );
}

export default function ResultCard({ r }: { r: Result }) {
  const [open, setOpen] = useState<Set<number>>(new Set(r.citations.slice(0, 1).map((c) => c.n)));
  const [fb, setFb] = useState<"agree" | "disagree" | "error" | null>(null);
  const badge = BADGE[r.answer];
  const toggle = (n: number) => setOpen((s) => { const t = new Set(s); t.has(n) ? t.delete(n) : t.add(n); return t; });

  async function feedback(agree: boolean) {
    try { await sendFeedback(r.id, agree); setFb(agree ? "agree" : "disagree"); } catch { setFb("error"); }
  }

  return (
    <article className="space-y-5 rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
      {r.warnings.map((w) => (
        <p key={w} className="rounded-md bg-amber-50 px-3 py-2 text-sm text-amber-800">{w}</p>
      ))}
      <header className="flex flex-wrap items-center gap-3">
        <span className={`rounded-full px-3 py-1 text-sm font-semibold ${badge.cls}`}>{badge.label}</span>
        <span className="text-sm text-slate-600">confidence {pct(r.confidence)}</span>
        <span className="ml-auto text-xs uppercase text-slate-400">{r.language}</span>
      </header>
      <p className="text-sm italic text-slate-600">“{r.hypothesis}”</p>
      {WHY[r.reason] && <p className="text-sm font-medium text-slate-700">{WHY[r.reason]}</p>}
      <Explanation text={r.explanation} onCite={(n) => setOpen((s) => new Set(s).add(n))} />

      {r.citations.length > 0 && (
        <section>
          <h2 className="mb-2 text-sm font-semibold text-slate-700">Citations</h2>
          <ol className="space-y-2">
            {r.citations.map((c) => <CitationItem key={c.n} c={c} open={open.has(c.n)} toggle={() => toggle(c.n)} />)}
          </ol>
        </section>
      )}

      {r.checked_not_decisive.length > 0 && (
        <section>
          <h2 className="mb-2 text-sm font-semibold text-slate-700">Checked but not decisive</h2>
          <ul className="space-y-2 text-sm">
            {r.checked_not_decisive.map((c) => (
              <li key={c.url} className="rounded-lg bg-slate-50 p-3">
                <a href={c.url} target="_blank" rel="noopener noreferrer" className="font-medium hover:underline">{c.title}</a>
                <span className="text-xs text-slate-500"> · {c.domain} · {c.published === "unknown" ? "date unknown" : c.published}</span>
                <p className="mt-1 text-xs text-slate-600">{c.evidence}</p>
              </li>
            ))}
          </ul>
        </section>
      )}

      <details className="text-xs text-slate-500">
        <summary className="cursor-pointer select-none">Details</summary>
        <dl className="mt-2 grid grid-cols-[8rem_1fr] gap-1">
          <dt>Search queries</dt><dd>{r.queries.join(" · ")}</dd>
          <dt>Models</dt><dd>{Object.entries(r.models).map(([k, v]) => `${k}: ${v}`).join(" · ")}</dd>
          <dt>Scores</dt><dd>S {r.S.toFixed(3)} · R {r.R.toFixed(3)} (τ {r.thresholds.tau}, δ {r.thresholds.delta})</dd>
          <dt>Time</dt><dd>{Object.entries(r.timing_ms).map(([k, v]) => `${k} ${(v / 1000).toFixed(1)} s`).join(" · ")}</dd>
          <dt>Check id</dt><dd>{r.id}</dd>
        </dl>
      </details>

      <footer className="flex flex-wrap items-center gap-2 border-t border-slate-100 pt-4 text-sm">
        <span className="text-slate-600">Is this answer right?</span>
        <button onClick={() => feedback(true)} disabled={fb !== null} className="rounded-md border border-slate-300 px-3 py-1 hover:bg-slate-50 disabled:opacity-50">Agree</button>
        <button onClick={() => feedback(false)} disabled={fb !== null} className="rounded-md border border-slate-300 px-3 py-1 hover:bg-slate-50 disabled:opacity-50">Disagree</button>
        {fb === "agree" || fb === "disagree" ? <span className="text-xs text-slate-500">Saved, thanks.</span> : null}
        {fb === "error" ? <span className="text-xs text-rose-600">Could not save feedback.</span> : null}
      </footer>
      <p className="text-xs text-slate-400">Automated research tool; check sources before relying on the answer.</p>
    </article>
  );
}
