"use client";
import { useState } from "react";
import { sendFeedback } from "@/lib/api";
import type { Citation, Lang, Result } from "@/lib/types";

const BADGE_CLS = { TRUE: "bg-emerald-600 text-white", FALSE: "bg-rose-600 text-white", NOT_GIVEN: "bg-slate-500 text-white" };

// Labels of the result card in both languages. Evidence quotes are never translated:
// they are the exact text the verifier scored.
const UI = {
  en: {
    answer: { TRUE: "True", FALSE: "False", NOT_GIVEN: "Not Given" },
    why: { no_decisive_evidence: "No decisive evidence was found.", sources_disagree: "The sources disagree, so both sides are cited." } as Record<string, string>,
    confidence: "confidence", citations: "Citations", checked: "Checked but not decisive",
    supports: "Supports", contradicts: "Contradicts", dateUnknown: "date unknown",
    verifier: "Verifier", relevance: "relevance", retrieved: "retrieved", open: "Open page ↗",
    details: "Details", queries: "Search queries", models: "Models", scores: "Scores", time: "Time", id: "Check id",
    right: "Is this answer right?", agree: "Agree", disagree: "Disagree", saved: "Saved, thanks.", fbError: "Could not save feedback.",
    disclaimer: "Automated research tool; check sources before relying on the answer.",
    noText: "This older check was saved before answers were written in both languages; showing the original.",
    claimIn: "claim in", langName: { vi: "Vietnamese", en: "English" },
  },
  vi: {
    answer: { TRUE: "Đúng", FALSE: "Sai", NOT_GIVEN: "Không đủ căn cứ" },
    why: { no_decisive_evidence: "Không tìm thấy bằng chứng quyết định.", sources_disagree: "Các nguồn mâu thuẫn nhau, nên cả hai phía đều được trích dẫn." } as Record<string, string>,
    confidence: "độ tin cậy", citations: "Nguồn trích dẫn", checked: "Đã đọc nhưng chưa đủ để kết luận",
    supports: "Ủng hộ", contradicts: "Mâu thuẫn", dateUnknown: "không rõ ngày",
    verifier: "Mô hình kiểm chứng", relevance: "mức liên quan", retrieved: "truy cập lúc", open: "Mở trang ↗",
    details: "Chi tiết", queries: "Truy vấn tìm kiếm", models: "Mô hình", scores: "Điểm", time: "Thời gian", id: "Mã kiểm tra",
    right: "Câu trả lời này có đúng không?", agree: "Đồng ý", disagree: "Không đồng ý", saved: "Đã lưu, cảm ơn bạn.", fbError: "Không lưu được phản hồi.",
    disclaimer: "Công cụ nghiên cứu tự động; hãy kiểm tra nguồn trước khi dựa vào câu trả lời.",
    noText: "Lần kiểm tra cũ này được lưu trước khi câu trả lời có cả hai ngôn ngữ; đang hiển thị bản gốc.",
    claimIn: "giả thuyết bằng", langName: { vi: "tiếng Việt", en: "tiếng Anh" },
  },
};
type UIText = (typeof UI)["en"];

function LangSwitch({ lang, setLang }: { lang: Lang; setLang: (l: Lang) => void }) {
  return (
    <div role="group" aria-label="Answer language" className="inline-flex overflow-hidden rounded-md border border-slate-300 text-xs font-medium">
      {(["vi", "en"] as Lang[]).map((l) => (
        <button key={l} type="button" onClick={() => setLang(l)} aria-pressed={lang === l}
          className={`px-2.5 py-1 ${lang === l ? "bg-sky-700 text-white" : "bg-white text-slate-600 hover:bg-slate-50"}`}>
          {l === "vi" ? "Tiếng Việt" : "English"}
        </button>
      ))}
    </div>
  );
}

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

function CitationItem({ c, open, toggle, t }: { c: Citation; open: boolean; toggle: () => void; t: UIText }) {
  const supports = c.stance === "SUPPORTS";
  return (
    <li id={`cite-${c.n}`} className="rounded-lg border border-slate-200 p-3">
      <button onClick={toggle} className="flex w-full items-start gap-3 text-left" aria-expanded={open}>
        <span className="mt-0.5 shrink-0 rounded bg-slate-100 px-1.5 text-xs font-semibold text-slate-700">[{c.n}]</span>
        <span className="min-w-0 flex-1">
          <span className="block truncate font-medium">{c.title}</span>
          <span className="text-xs text-slate-500">
            {c.domain} · {c.published === "unknown" ? t.dateUnknown : c.published}
          </span>
        </span>
        <span className={`shrink-0 rounded px-1.5 py-0.5 text-xs font-medium ${supports ? "bg-emerald-50 text-emerald-700" : "bg-rose-50 text-rose-700"}`}>
          {supports ? t.supports : t.contradicts} · {pct(c.weight)}
        </span>
      </button>
      {open && (
        <div className="mt-3 space-y-2 pl-9 text-sm">
          <blockquote className="border-l-2 border-amber-300 pl-3"><mark>{c.evidence}</mark></blockquote>
          <p className="text-xs text-slate-500">
            {t.verifier} S {pct(c.scores.S)} · R {pct(c.scores.R)} · NEI {pct(c.scores.N)} · {t.relevance} {pct(c.relevance)} · {t.retrieved} {c.retrieved_at}
          </p>
          <a href={c.url} target="_blank" rel="noopener noreferrer" className="text-xs font-medium text-sky-700 hover:underline">
            {t.open}
          </a>
        </div>
      )}
    </li>
  );
}

export default function ResultCard({ r }: { r: Result }) {
  const [open, setOpen] = useState<Set<number>>(new Set(r.citations.slice(0, 1).map((c) => c.n)));
  const [fb, setFb] = useState<"agree" | "disagree" | "error" | null>(null);
  const [lang, setLang] = useState<Lang>(r.language);
  const t = UI[lang];
  const text = r.explanations?.[lang];
  const warnings = r.warnings_by_lang?.[lang] ?? r.warnings;
  const toggle = (n: number) => setOpen((s) => { const t = new Set(s); t.has(n) ? t.delete(n) : t.add(n); return t; });

  async function feedback(agree: boolean) {
    try { await sendFeedback(r.id, agree); setFb(agree ? "agree" : "disagree"); } catch { setFb("error"); }
  }

  return (
    <article className="space-y-5 rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
      {warnings.map((w) => (
        <p key={w} className="rounded-md bg-amber-50 px-3 py-2 text-sm text-amber-800">{w}</p>
      ))}
      <header className="flex flex-wrap items-center gap-3">
        <span className={`rounded-full px-3 py-1 text-sm font-semibold ${BADGE_CLS[r.answer]}`}>{t.answer[r.answer]}</span>
        <span className="text-sm text-slate-600">{t.confidence} {pct(r.confidence)}</span>
        <span className="ml-auto flex items-center gap-2">
          <span className="text-xs text-slate-400">{t.claimIn} {t.langName[r.language]}</span>
          <LangSwitch lang={lang} setLang={setLang} />
        </span>
      </header>
      <p className="text-sm italic text-slate-600">“{r.hypothesis}”</p>
      {t.why[r.reason] && <p className="text-sm font-medium text-slate-700">{t.why[r.reason]}</p>}
      {!text && lang !== r.language && <p className="text-xs text-slate-500">{t.noText}</p>}
      <Explanation text={text ?? r.explanation} onCite={(n) => setOpen((s) => new Set(s).add(n))} />

      {r.citations.length > 0 && (
        <section>
          <h2 className="mb-2 text-sm font-semibold text-slate-700">{t.citations}</h2>
          <ol className="space-y-2">
            {r.citations.map((c) => <CitationItem key={c.n} c={c} t={t} open={open.has(c.n)} toggle={() => toggle(c.n)} />)}
          </ol>
        </section>
      )}

      {r.checked_not_decisive.length > 0 && (
        <section>
          <h2 className="mb-2 text-sm font-semibold text-slate-700">{t.checked}</h2>
          <ul className="space-y-2 text-sm">
            {r.checked_not_decisive.map((c) => (
              <li key={c.url} className="rounded-lg bg-slate-50 p-3">
                <a href={c.url} target="_blank" rel="noopener noreferrer" className="font-medium hover:underline">{c.title}</a>
                <span className="text-xs text-slate-500"> · {c.domain} · {c.published === "unknown" ? t.dateUnknown : c.published}</span>
                <p className="mt-1 text-xs text-slate-600">{c.evidence}</p>
              </li>
            ))}
          </ul>
        </section>
      )}

      <details className="text-xs text-slate-500">
        <summary className="cursor-pointer select-none">{t.details}</summary>
        <dl className="mt-2 grid grid-cols-[8rem_1fr] gap-1">
          <dt>{t.queries}</dt><dd>{r.queries.join(" · ")}</dd>
          <dt>{t.models}</dt><dd>{Object.entries(r.models).map(([k, v]) => `${k}: ${v}`).join(" · ")}</dd>
          <dt>{t.scores}</dt><dd>S {r.S.toFixed(3)} · R {r.R.toFixed(3)} (τ {r.thresholds.tau}, δ {r.thresholds.delta})</dd>
          <dt>{t.time}</dt><dd>{Object.entries(r.timing_ms).map(([k, v]) => `${k} ${(v / 1000).toFixed(1)} s`).join(" · ")}</dd>
          <dt>{t.id}</dt><dd>{r.id}</dd>
        </dl>
      </details>

      <footer className="flex flex-wrap items-center gap-2 border-t border-slate-100 pt-4 text-sm">
        <span className="text-slate-600">{t.right}</span>
        <button onClick={() => feedback(true)} disabled={fb !== null} className="rounded-md border border-slate-300 px-3 py-1 hover:bg-slate-50 disabled:opacity-50">{t.agree}</button>
        <button onClick={() => feedback(false)} disabled={fb !== null} className="rounded-md border border-slate-300 px-3 py-1 hover:bg-slate-50 disabled:opacity-50">{t.disagree}</button>
        {fb === "agree" || fb === "disagree" ? <span className="text-xs text-slate-500">{t.saved}</span> : null}
        {fb === "error" ? <span className="text-xs text-rose-600">{t.fbError}</span> : null}
      </footer>
      <p className="text-xs text-slate-400">{t.disclaimer}</p>
    </article>
  );
}
