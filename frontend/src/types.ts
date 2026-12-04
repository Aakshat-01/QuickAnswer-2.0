export type DocumentStatus = "QUEUED" | "PROCESSING" | "READY" | "FAILED";

export interface UserProfile {
  userId: string;
  email: string;
  name: string;
  dailyCap: number;
}

export interface AuthResponse {
  token: string;
  refreshToken: string;
  tokenType?: string;
  expiresIn?: number;
  user: UserProfile;
}

export interface DocumentItem {
  documentId: string;
  filename: string;
  fileType: string;
  status: DocumentStatus;
  pages: number;
  chunkCount: number;
  sizeBytes: number;
  createdAt: string;
  error?: string | null;
}

export interface Citation {
  index: number;
  filename?: string | null;
  documentId?: string | null;
  page?: number | null;
  section?: string | null;
  chunkId?: string | null;
  excerpt: string;
  url?: string | null;
  title?: string | null;
  score?: number | null;
}

export interface ChatItem {
  chatId: string;
  documentId: string;
  documentIds: string[];
  title: string;
  summary: string;
  messageCount: number;
  createdAt: string;
  updatedAt: string;
}

export interface MessageItem {
  messageId: string;
  role: "user" | "assistant";
  text: string;
  citations: Citation[];
  agentUsed?: string | null;
  agentRoute?: string | null;
  latencyMs?: number | null;
  createdAt: string;
  retryable?: boolean;
  originalQuestion?: string;
}

export interface UsageInfo {
  questionsToday: number;
  dailyCap: number;
}

export interface HealthInfo {
  status: string;
  groqConfigured: boolean;
  geminiConfigured: boolean;
  serperConfigured: boolean;
}

export interface EvalMetrics {
  retrievalRecallAt5: number;
  citationAccuracy: number;
  groundedness: number;
  refusalAccuracy: number;
  p50LatencyMs: number;
  p95LatencyMs: number;
  avgWouldBeCostUsd: number;
  actualCostInr: number;
  totalQuestions: number;
}

export interface EvalPerQuestionResult {
  document: string;
  question: string;
  type: string;
  expectedPages: number[];
  retrievedPages: number[];
  citedPages: number[];
  answer: string;
  latencyMs: number;
  passed: boolean;
}

export interface EvalRunResult {
  runId: string;
  status: string;
  datasetVersion: string;
  metrics?: EvalMetrics | null;
  perQuestion: EvalPerQuestionResult[];
  createdAt: string;
  error?: string | null;
}
