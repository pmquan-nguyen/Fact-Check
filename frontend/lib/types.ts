export type Lang = "vi" | "en";
export type Answer = "TRUE" | "FALSE" | "NOT_GIVEN";
export type Reason = "supported_by_evidence" | "contradicted_by_evidence" | "no_decisive_evidence" | "sources_disagree";
export type Scores = { S: number; R: number; N: number };

export type Citation = {
  n: number; url: string; title: string; domain: string; published: string; retrieved_at: string;
  evidence: string; stance: "SUPPORTS" | "CONTRADICTS"; scores: Scores; relevance: number; weight: number;
};
export type Checked = {
  url: string; title: string; domain: string; published: string; evidence: string; scores: Scores; relevance: number;
};
export type Result = {
  id: string; created_at: string; hypothesis: string; language: "vi" | "en";
  answer: Answer; reason: Reason; confidence: number; S: number; R: number; explanation: string;
  explanations?: Partial<Record<Lang, string>>; warnings_by_lang?: Partial<Record<Lang, string[]>>;
  citations: Citation[]; checked_not_decisive: Checked[]; queries: string[];
  models: Record<string, string>; thresholds: Record<string, number>; timing_ms: Record<string, number>;
  warnings: string[];
};
export type Stage = "searching" | "reading" | "verifying" | "writing";
export type HistoryItem = { id: string; created_at: string; hypothesis: string; language: string; answer: Answer; confidence: number };
