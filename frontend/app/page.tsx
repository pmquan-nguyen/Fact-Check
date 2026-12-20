"use client";
import { useEffect, useRef, useState } from "react";
import Progress from "@/components/Progress";
import ResultCard from "@/components/ResultCard";
import { getCheck, verify, type VerifyInput } from "@/lib/api";
import type { Result, Stage } from "@/lib/types";

const VI = /[ăâđêôơưạảấầẩẫậắằẳẵặẹẻẽếềểễệỉịọỏốồổỗộớờởỡợụủứừửữựỳỵỷỹ]/i;
const EXAMPLES = ["Hà Nội là thủ đô của Việt Nam", "Vịnh Hạ Long được UNESCO công nhận là Di sản thiên nhiên thế giới", "The Eiffel Tower is in Berlin"];

export default function CheckPage() {
  const [hypothesis, setHypothesis] = useState("");
  const [language, setLanguage] = useState<VerifyInput["language"]>("auto");
  const [maxSources, setMaxSources] = useState(5);
  const [llm, setLlm] = useState(false);
  const [deep, setDeep] = useState(false);
  const [running, setRunning] = useState(false);
  const [stage, setStage] = useState<Stage | null>(null);
  const [sources, setSources] = useState<{ url: string; title: string }[]>([]);
  const [result, setResult] = useState<Result | null>(null);
  const [error, setError] = useState<string | null>(null);
  const abort = useRef<AbortController | null>(null);

  // Reopen a stored check: /?id=chk_...
  useEffect(() => {
    const id = new URLSearchParams(window.location.search).get("id");
    if (!id) return;
    getCheck(id).then((r) => { setResult(r); setHypothesis(r.hypothesis); }).catch(() => setError("That check is not in the history."));
  }, []);

  const text = hypothesis.trim();
  const valid = text.length >= 5 && text.length <= 500;
  const detected = text ? (VI.test(text) ? "vi" : "en") : null;

  async function run() {
    if (!valid || running) return;
    abort.current?.abort();
    abort.current = new AbortController();
    setRunning(true); setStage("searching"); setSources([]); setResult(null); setError(null);
    window.history.replaceState(null, "", "/");
    await verify({ hypothesis: text, language, max_sources: maxSources, explain_with_llm: llm, deep }, {
      onStage: setStage,
      onSource: (s) => setSources((x) => [...x, s]),
      onResult: (r) => { setResult(r); window.history.replaceState(null, "", `/?id=${r.id}`); },
      onError: (e) => setError(e.message),
    }, abort.current.signal).catch((e) => { if (e?.name !== "AbortError") setError(String(e)); });
    setRunning(false);
  }

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-semibold">Check a hypothesis</h1>
        <p className="mt-1 text-sm text-slate-600">
          Type a claim in Vietnamese or English. The site searches the web, reads the pages, and answers
          True, False or Not Given with the sources it used.
        </p>
      </div>

      <form onSubmit={(e) => { e.preventDefault(); run(); }} className="space-y-4 rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
        <label className="block">
          <span className="text-sm font-medium">Hypothesis</span>
          <textarea
            value={hypothesis} onChange={(e) => setHypothesis(e.target.value)} maxLength={500} rows={3} required
            onKeyDown={(e) => { if (e.key === "Enter" && (e.metaKey || e.ctrlKey)) run(); }}
            placeholder="Hà Nội là thủ đô của Việt Nam"
            className="mt-1 w-full rounded-lg border border-slate-300 p-3 focus:border-sky-500 focus:outline-none focus:ring-2 focus:ring-sky-100"
          />
          <span className={`text-xs ${text.length > 0 && !valid ? "text-rose-600" : "text-slate-400"}`}>
            {text.length}/500 characters{text.length > 0 && text.length < 5 ? " (at least 5)" : ""}
          </span>
        </label>

        <div className="flex flex-wrap items-end gap-6 text-sm">
          <fieldset>
            <legend className="mb-1 font-medium">Language</legend>
            <div className="inline-flex overflow-hidden rounded-lg border border-slate-300">
              {(["auto", "vi", "en"] as const).map((l) => (
                <button type="button" key={l} onClick={() => setLanguage(l)} aria-pressed={language === l}
                  className={`px-3 py-1.5 ${language === l ? "bg-slate-900 text-white" : "bg-white hover:bg-slate-50"}`}>
                  {l === "auto" ? `Auto${detected ? ` (${detected})` : ""}` : l.toUpperCase()}
                </button>
              ))}
            </div>
          </fieldset>
          <label>
            <span className="mb-1 block font-medium">Max sources</span>
            <input type="number" min={3} max={10} value={maxSources}
              onChange={(e) => setMaxSources(Math.min(10, Math.max(3, Number(e.target.value) || 5)))}
              className="w-20 rounded-lg border border-slate-300 px-2 py-1.5" />
          </label>
          <label className="flex items-center gap-2"
            title="Qwen3 4B reasons step by step over the 3 most relevant passages. Much more accurate on web text, but takes about 1 to 2 minutes. Needs the Ollama app with qwen3:4b pulled.">
            <input type="checkbox" checked={deep} onChange={(e) => setDeep(e.target.checked)} />
            <span>Deep verification <span className="text-slate-400">(Qwen3 thinking, ~1–2 min)</span></span>
          </label>
          <label className="flex items-center gap-2" title="Needs the Ollama app with qwen3:8b pulled">
            <input type="checkbox" checked={llm} onChange={(e) => setLlm(e.target.checked)} />
            <span>Write the answer with Qwen3 8B (Ollama)</span>
          </label>
          <button type="submit" disabled={!valid || running}
            className="ml-auto rounded-lg bg-sky-600 px-5 py-2 font-medium text-white hover:bg-sky-700 disabled:cursor-not-allowed disabled:bg-slate-300">
            {running ? "Checking…" : "Check"}
          </button>
        </div>

        <div className="flex flex-wrap gap-2 text-xs">
          <span className="text-slate-400">Try:</span>
          {EXAMPLES.map((ex) => (
            <button type="button" key={ex} onClick={() => setHypothesis(ex)} className="rounded-full bg-slate-100 px-2 py-0.5 text-slate-600 hover:bg-slate-200">{ex}</button>
          ))}
        </div>
      </form>

      {(running || (stage && !result && !error)) && <Progress stage={stage} done={!running} sources={sources} deep={deep} />}
      {error && <p className="rounded-lg bg-rose-50 px-4 py-3 text-sm text-rose-700">{error}</p>}
      {result && <ResultCard key={result.id} r={result} />}
    </div>
  );
}
