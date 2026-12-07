export const FEATURES = [
  "Conductivity (Max)",
  "pH (Max)",
  "pH (Min)",
  "Conductivity (Min)",
  "Conductivity (Mean)",
  "DO (Max)",
  "DO (Mean)",
  "DO (Min)",
  "Temp (Mean)",
  "Temp (Min)",
  "Temp (Max)",
] as const;

export interface AskRequest {
  question: string;
  location?: number;
  features?: number[];
}

export interface AskResponse {
  question: string;
  answer: string;
  sources: string[];
  prediction?: string;
}

export interface HistoryItem extends AskResponse {
  id: string;
  createdAt: string;
}
