import type { Metadata } from "next";
import Link from "next/link";
import "./globals.css";

export const metadata: Metadata = {
  title: "Fact-Check (local)",
  description: "Check a hypothesis against web sources with local models: ViFactCheck for Vietnamese, MiniCheck + DeBERTa for English.",
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en">
      <body>
        <header className="border-b border-slate-200 bg-white">
          <nav className="mx-auto flex max-w-3xl items-center gap-6 px-4 py-3 text-sm">
            <Link href="/" className="font-semibold text-slate-900">Fact-Check</Link>
            <Link href="/" className="text-slate-600 hover:text-slate-900">Check</Link>
            <Link href="/history/" className="text-slate-600 hover:text-slate-900">History</Link>
            <Link href="/about/" className="text-slate-600 hover:text-slate-900">About</Link>
            <span className="ml-auto text-xs text-slate-400">runs on local models</span>
          </nav>
        </header>
        <main className="mx-auto max-w-3xl px-4 py-8">{children}</main>
        <footer className="mx-auto max-w-3xl px-4 pb-10 text-xs text-slate-400">
          Automated research tool; check sources before relying on the answer.
        </footer>
      </body>
    </html>
  );
}
