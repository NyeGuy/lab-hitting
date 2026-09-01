import type { AtBatTrace, PolicyFile } from "./hitting";

export function pythonApiUrl(): string {
  if (typeof process !== "undefined" && process.env.NEXT_PUBLIC_API_URL) {
    return process.env.NEXT_PUBLIC_API_URL.replace(/\/$/, "");
  }
  return "http://127.0.0.1:8765";
}

async function api<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${pythonApiUrl()}${path}`, {
    ...init,
    headers: { "Content-Type": "application/json", ...(init?.headers ?? {}) },
  });
  const data = (await res.json()) as T & { error?: string };
  if (!res.ok) throw new Error(data.error || `${res.status} ${path}`);
  return data;
}

export async function fetchRoster(): Promise<{
  pitchers: string[];
  batters: string[];
  inventory: { pitchers: Record<string, boolean>; batters: Record<string, boolean> };
}> {
  return api("/api/roster");
}

export async function fetchLocalAtBat(body: {
  pitcher: string;
  batter: string;
  seed: number;
  scripted?: boolean;
}): Promise<AtBatTrace> {
  return api("/api/at-bat", { method: "POST", body: JSON.stringify(body) });
}

export type TrainStatus = {
  status: string;
  side: string;
  archetype: string;
  vs: string;
  steps: number;
  steps_done: number;
  log: string[];
  error: string;
  policy_path: string;
  inventory: { pitchers: Record<string, boolean>; batters: Record<string, boolean> };
};

export async function fetchTrainStatus(): Promise<TrainStatus> {
  return api("/api/train/status");
}

export async function startTrain(body: {
  side: "pitcher" | "batter";
  archetype: string;
  vs: string;
  steps: number;
}): Promise<TrainStatus> {
  return api("/api/train/start", { method: "POST", body: JSON.stringify(body) });
}

export async function stopTrain(): Promise<TrainStatus> {
  return api("/api/train/stop", { method: "POST", body: "{}" });
}

export async function loadPolicies(): Promise<PolicyFile> {
  try {
    const res = await fetch("/policies.json", { cache: "no-store" });
    if (!res.ok) return { pitchers: {}, batters: {} };
    return (await res.json()) as PolicyFile;
  } catch {
    return { pitchers: {}, batters: {} };
  }
}
