"use client";
import Link from "next/link";
import { useEffect, useState } from "react";
import { listHistory } from "@/lib/api";
import type { HistoryItem } from "@/lib/types";

const LABEL = { TRUE: "True", FALSE: "False", NOT_GIVEN: "Not Given" };
const CLS = { TRUE: "text-emerald-700", FALSE: "text-rose-700", NOT_GIVEN: "text-slate-500" };

export default function HistoryPage() {
  const [items, setItems] = useState<HistoryItem[] | null>(null);
  const [error, setError] = useState<string | null>(null);
  useEffect(() => { listHistory().then(setItems).catch(() => setError("Cannot reach the backend. Is ./run.sh running?")); }, []);

  return (
    <div className="space-y-4">
      <h1 className="text-2xl font-semibold">History</h1>
      <p className="text-sm text-slate-600">Past checks are stored on this computer (SQLite in data/). Open one to see its sources again.</p>
      {error && <p className="rounded-lg bg-rose-50 px-4 py-3 text-sm text-rose-700">{error}</p>}
      {items && items.length === 0 && <p className="text-sm text-slate-500">No checks yet.</p>}
      <ul className="divide-y divide-slate-200 rounded-xl border border-slate-200 bg-white">
        {items?.map((it) => (
          <li key={it.id}>
            <Link href={`/?id=${it.id}`} className="flex items-center gap-4 px-4 py-3 hover:bg-slate-50">
              <span className={`w-20 shrink-0 text-sm font-semibold ${CLS[it.answer]}`}>{LABEL[it.answer]}</span>
              <span className="min-w-0 flex-1 truncate text-sm">{it.hypothesis}</span>
              <span className="shrink-0 text-xs text-slate-400">{it.language} · {it.created_at.replace("T", " ").slice(0, 16)}</span>
            </Link>
          </li>
        ))}
      </ul>
    </div>
  );
}
