"use client";
import { useEffect, useState } from "react";
import { health } from "@/lib/api";

type Health = {
  models: { mode: string; loaded: Record<string, boolean>; vi_verifier: string; en_verifier: string; load_error: string | null };
  searxng: { ok: boolean; url: string };
  ollama: { ok: boolean; model: string; model_pulled: boolean };
  thresholds: { tau: number; delta: number };
};

function Dot({ ok }: { ok: boolean }) {
  return <span className={`inline-block h-2 w-2 rounded-full ${ok ? "bg-emerald-500" : "bg-slate-300"}`} />;
}

const MODELS = [
  ["Vietnamese verifier", "BaoNhan/cafebert-ViFactCheck-GE + BaoNhan/velectra-base-ViFactCheck-GE", "Fine-tuned on ViFactCheck (Vietnamese news, gold evidence). Their Supported / Refuted / NEI probabilities are averaged."],
  ["English verifier", "lytang/MiniCheck-Flan-T5-Large (770M)", "Best published fact-checker under 1B on LLM-AggreFact. Gives p(supported)."],
  ["English refute vs NEI", "MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli (~435M)", "NLI model that splits MiniCheck's “unsupported” into contradiction (False) or neutral (Not Given)."],
  ["Evidence reranker", "BAAI/bge-reranker-v2-m3 (~568M)", "Multilingual; picks the 8 sentence windows most relevant to the hypothesis."],
  ["Language ID", "lingua-py", "vi or en; the toggle overrides it."],
  ["Answer writer (optional)", "qwen3:8b via Ollama", "Only rewords the verdict with [n] citations. It never decides the label."],
];

export default function AboutPage() {
  const [h, setH] = useState<Health | null>(null);
  const [err, setErr] = useState(false);
  useEffect(() => { health().then(setH).catch(() => setErr(true)); }, []);

  return (
    <div className="space-y-8 text-sm leading-relaxed">
      <section className="space-y-2">
        <h1 className="text-2xl font-semibold">About</h1>
        <p>
          Every model runs on this computer. Web search goes through a self-hosted SearXNG, so no paid API is used.
          Verdicts come only from small classifiers; the optional language model only writes the sentence you read.
        </p>
      </section>

      <section className="rounded-xl border border-slate-200 bg-white p-4">
        <h2 className="mb-2 font-semibold">Status</h2>
        {err && <p className="text-rose-700">Cannot reach the backend.</p>}
        {h && (
          <ul className="space-y-1">
            <li><Dot ok={h.models.mode === "real"} /> Models: {h.models.mode === "stub" ? "STUB mode, verdicts are placeholders" : "real local models"}
              {" "}({Object.entries(h.models.loaded).map(([k, v]) => `${k} ${v ? "loaded" : "loads on first use"}`).join(", ")})</li>
            {h.models.load_error && <li className="text-rose-700">Model load error: {h.models.load_error}</li>}
            <li><Dot ok={h.searxng.ok} /> SearXNG {h.searxng.ok ? "running" : "not reachable: run docker compose up -d"}</li>
            <li><Dot ok={h.ollama.ok && h.ollama.model_pulled} /> Ollama {h.ollama.ok ? (h.ollama.model_pulled ? `ready (${h.ollama.model})` : `running, but ${h.ollama.model} is not pulled`) : "not running (optional)"}</li>
          </ul>
        )}
      </section>

      <section>
        <h2 className="mb-2 font-semibold">Models</h2>
        <table className="w-full border-collapse text-left">
          <tbody>
            {MODELS.map(([role, id, why]) => (
              <tr key={role} className="border-t border-slate-200 align-top">
                <td className="w-40 py-2 pr-3 font-medium">{role}</td>
                <td className="py-2"><code className="text-xs">{id}</code><p className="text-slate-600">{why}</p></td>
              </tr>
            ))}
          </tbody>
        </table>
      </section>

      <section className="space-y-2">
        <h2 className="font-semibold">How the verdict is decided</h2>
        <p>
          Each evidence window gets probabilities p(S), p(R), p(N). It is weighted by its relevance r (0 to 1) and its source c
          (1.0 for established news, government and reference sites, 0.7 otherwise). The site keeps the strongest weighted support
          S = max r·c·p(S) and the strongest weighted refutation R = max r·c·p(R).
        </p>
        <ul className="list-disc space-y-1 pl-5">
          <li><b>True</b> when S ≥ τ and S − R ≥ δ; <b>False</b> when R ≥ τ and R − S ≥ δ.</li>
          <li><b>Not Given</b> when the two sides are within δ of each other (both are cited), or neither reaches τ.</li>
          <li>τ = {h?.thresholds.tau ?? 0.6}, δ = {h?.thresholds.delta ?? 0.15}. One clear sentence from a good source is enough; unrelated sentences do not water it down.</li>
        </ul>
      </section>

      <section className="space-y-2">
        <h2 className="font-semibold">Limits</h2>
        <ul className="list-disc space-y-1 pl-5">
          <li>If search does not find the key page, the answer is Not Given even when the claim is true or false.</li>
          <li>ViFactCheck is built from Vietnamese news, so the Vietnamese verifier is weaker on science, health and social-media text.</li>
          <li>The classifiers can be confidently wrong, especially on numbers (for example “higher than 3,000 m” against “3,143 m”). Always read the cited sentence.</li>
          <li>Very recent events may not be indexed yet; check the publish dates.</li>
          <li>Images, video and numbers inside tables are not checked.</li>
        </ul>
      </section>
    </div>
  );
}
