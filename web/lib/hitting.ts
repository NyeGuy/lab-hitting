/** Browser port of src/lab_hitting/roster.py + at-bat count rules. Do not invent mechanics. */

export const PITCHERS = ["fast", "curve", "splitter", "change"] as const;
export const BATTERS = ["pull", "push", "slugging", "contact"] as const;
export type PitcherName = (typeof PITCHERS)[number];
export type BatterName = (typeof BATTERS)[number];

export const LOCATION_NAMES = [
  "high-inside",
  "high-middle",
  "high-outside",
  "middle-inside",
  "middle-middle",
  "middle-outside",
  "low-inside",
  "low-middle",
  "low-outside",
  "ball-inside",
  "ball-outside",
  "ball-high",
  "ball-low",
] as const;

export const N_STRIKES = 9;
export const BALL_INSIDE = 9;
export const BALL_OUTSIDE = 10;
export const BALL_HIGH = 11;
export const BALL_LOW = 12;
export const N_LOCATIONS = 13;
export const TAKE_ACTION = 0;
export const HEART_ZONE = 4;
export const MAX_PITCHES = 12;
export const PITCHER_OBS = 4;
export const BATTER_OBS = 2 + N_LOCATIONS + 1;

export type Pitch = {
  name: string;
  aim: number;
  arrival: number;
  read: number;
  speed: number;
};

export type LinearPolicy = {
  obs_dim: number;
  n_actions: number;
  W: number[][];
  b: number[];
};

export type PolicyFile = {
  pitchers: Record<string, LinearPolicy>;
  batters: Record<string, LinearPolicy>;
};

export type PitchTrace = {
  n: number;
  name: string;
  aim: number;
  aim_name: string;
  read: number;
  read_name: string;
  arrival: number;
  arrival_name: string;
  speed: number;
  in_zone: boolean;
  batter_action: number;
  swing: string;
  outcome: string;
  readable: string;
  balls: number;
  strikes: number;
};

export type AtBatTrace = {
  pitcher: string;
  batter: string;
  seed: number;
  pitcher_source: "trained" | "scripted";
  batter_source: "trained" | "scripted";
  result: string;
  balls: number;
  strikes: number;
  n_pitches: number;
  pitches: PitchTrace[];
};

export function isStrike(location: number): boolean {
  return location >= 0 && location < N_STRIKES;
}

export function locationName(location: number): string {
  return LOCATION_NAMES[location] ?? `loc-${location}`;
}

export function zoneRowCol(zone: number): [number, number] {
  const z = Math.trunc(zone);
  return [Math.floor(z / 3), z % 3];
}

function clipToLocation(row: number, col: number): number {
  if (row < 0) return BALL_HIGH;
  if (row > 2) return BALL_LOW;
  if (col < 0) return BALL_INSIDE;
  if (col > 2) return BALL_OUTSIDE;
  return row * 3 + col;
}

function breakDownAway(aim: number): number {
  if (!isStrike(aim)) {
    if (aim === BALL_HIGH) return BALL_OUTSIDE;
    return aim;
  }
  const [row, col] = zoneRowCol(aim);
  return clipToLocation(row + 1, col + 1);
}

function breakDown(aim: number): number {
  if (!isStrike(aim)) {
    if (aim === BALL_HIGH) return 1;
    return aim;
  }
  const [row, col] = zoneRowCol(aim);
  return clipToLocation(row + 1, col);
}

export function throwPitch(pitcher: PitcherName, aim: number): Pitch {
  const a = Math.trunc(aim);
  if (pitcher === "fast") return { name: "fast", aim: a, arrival: a, read: a, speed: 1.0 };
  if (pitcher === "change") return { name: "change", aim: a, arrival: a, read: a, speed: 0.45 };
  if (pitcher === "curve") {
    const arrival = breakDownAway(a);
    return { name: "curve", aim: a, arrival, read: a, speed: 0.65 };
  }
  const arrival = breakDown(a);
  return { name: "splitter", aim: a, arrival, read: a, speed: 0.8 };
}

function chebyshev(a: number, b: number): number {
  if (!isStrike(a) || !isStrike(b)) return 3;
  const [ar, ac] = zoneRowCol(a);
  const [br, bc] = zoneRowCol(b);
  return Math.max(Math.abs(ar - br), Math.abs(ac - bc));
}

function coverageDelta(batter: BatterName, arrival: number): number {
  if (!isStrike(arrival)) return 0;
  const [, col] = zoneRowCol(arrival);
  if (batter === "pull") return ([-1, 0, 1] as const)[col];
  if (batter === "push") return ([1, 0, -1] as const)[col];
  return 0;
}

function timingRowShift(batter: BatterName, speed: number): number {
  if (batter === "slugging" && speed <= 0.5) return -1;
  return 0;
}

export function resolveContact(pitch: Pitch, batter: BatterName, batterAction: number): string {
  if (batterAction === TAKE_ACTION) {
    return isStrike(pitch.arrival) ? "called_strike" : "ball";
  }
  const swing = Math.trunc(batterAction) - 1;
  if (!isStrike(pitch.arrival)) return "swinging_strike";

  let [swingRow, swingCol] = zoneRowCol(swing);
  swingRow += timingRowShift(batter, pitch.speed);
  const swungAt = clipToLocation(swingRow, swingCol);
  if (!isStrike(swungAt)) return "swinging_strike";

  const dist = chebyshev(swungAt, pitch.arrival) + coverageDelta(batter, pitch.arrival);

  if (batter === "slugging") {
    const heart = pitch.arrival === HEART_ZONE;
    if (dist <= 0) return heart ? "fair-hit" : "in-play";
    if (dist === 1 && heart) return "foul";
    return "swinging_strike";
  }
  if (batter === "contact") {
    if (dist <= 0) return "fair-hit";
    if (dist === 1) return "in-play";
    if (dist === 2) return "foul";
    return "swinging_strike";
  }
  if (dist <= 0) return "fair-hit";
  if (dist === 1) {
    const [arrivalRow] = zoneRowCol(pitch.arrival);
    const [swingR] = zoneRowCol(swungAt);
    return swingR === arrivalRow ? "in-play" : "foul";
  }
  return "swinging_strike";
}

export function readablePitchOutcome(outcome: string): string {
  if (outcome === "called_strike" || outcome === "swinging_strike") return "strike";
  if (outcome === "fair-hit") return "hit";
  return outcome;
}

export function scriptedBatterAction(batter: BatterName, read: number): number {
  if (!isStrike(read)) return TAKE_ACTION;
  const [row, col] = zoneRowCol(read);
  if (batter === "contact") return read + 1;
  if (batter === "pull") return clipToLocation(row, 0) + 1;
  if (batter === "push") return clipToLocation(row, 2) + 1;
  if (read === HEART_ZONE || (row === 1 && col === 1)) return HEART_ZONE + 1;
  return TAKE_ACTION;
}

export class SeededRng {
  private a: number;
  constructor(seed: number) {
    this.a = seed >>> 0;
  }
  random(): number {
    this.a = (this.a + 0x6d2b79f5) >>> 0;
    let t = Math.imul(this.a ^ (this.a >>> 15), 1 | this.a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  }
  integers(high: number): number {
    return Math.floor(this.random() * high);
  }
  choice<T>(items: readonly T[]): T {
    return items[this.integers(items.length)];
  }
}

const PREFERRED: Record<PitcherName, readonly number[]> = {
  fast: [0, 1, 2, 3, 4, 5, 6, 7, 8],
  curve: [0, 1, 3, 4],
  splitter: [0, 1, 2, 4],
  change: [1, 3, 4, 5, 7],
};

export function scriptedPitcherAim(pitcher: PitcherName, rng: SeededRng): number {
  if (rng.random() < 0.18) {
    return rng.choice([BALL_INSIDE, BALL_OUTSIDE, BALL_HIGH, BALL_LOW]);
  }
  const preferred = PREFERRED[pitcher];
  return preferred[rng.integers(preferred.length)];
}

export function greedy(policy: LinearPolicy, obs: number[]): number {
  let best = 0;
  let bestScore = -Infinity;
  for (let a = 0; a < policy.n_actions; a++) {
    let s = policy.b[a] ?? 0;
    const row = policy.W[a] ?? [];
    for (let i = 0; i < policy.obs_dim; i++) s += (row[i] ?? 0) * (obs[i] ?? 0);
    if (s > bestScore) {
      bestScore = s;
      best = a;
    }
  }
  return best;
}

export function pitcherObs(balls: number, strikes: number, nPitches: number): number[] {
  return [balls / 3, strikes / 2, Math.min(nPitches / MAX_PITCHES, 1), 1];
}

export function batterObs(balls: number, strikes: number, pitch: Pitch): number[] {
  const obs = Array(BATTER_OBS).fill(0);
  obs[0] = balls / 3;
  obs[1] = strikes / 2;
  obs[2 + pitch.read] = 1;
  obs[BATTER_OBS - 1] = pitch.speed;
  return obs;
}

function applyCount(balls: number, strikes: number, outcome: string): [number, number] {
  if (outcome === "ball") return [balls + 1, strikes];
  if (outcome === "called_strike" || outcome === "swinging_strike") return [balls, strikes + 1];
  if (outcome === "foul" && strikes < 2) return [balls, strikes + 1];
  return [balls, strikes];
}

export function playAtBat(opts: {
  pitcher: PitcherName;
  batter: BatterName;
  seed?: number;
  pitcherPolicy?: LinearPolicy | null;
  batterPolicy?: LinearPolicy | null;
}): AtBatTrace {
  const pitcher = opts.pitcher;
  const batter = opts.batter;
  const seed = opts.seed ?? 0;
  const rng = new SeededRng(seed);
  let balls = 0;
  let strikes = 0;
  let nPitches = 0;
  let result = "";
  const pitches: PitchTrace[] = [];
  const pitcherPolicy = opts.pitcherPolicy ?? null;
  const batterPolicy = opts.batterPolicy ?? null;

  while (!result && nPitches < MAX_PITCHES) {
    const pObs = pitcherObs(balls, strikes, nPitches);
    const aim = pitcherPolicy ? greedy(pitcherPolicy, pObs) : scriptedPitcherAim(pitcher, rng);
    const pitch = throwPitch(pitcher, aim);
    const bObs = batterObs(balls, strikes, pitch);
    const batterAction = batterPolicy
      ? greedy(batterPolicy, bObs)
      : scriptedBatterAction(batter, pitch.read);
    const outcome = resolveContact(pitch, batter, batterAction);
    nPitches += 1;
    [balls, strikes] = applyCount(balls, strikes, outcome);
    let done = false;
    if (outcome === "fair-hit") {
      result = "hit";
      done = true;
    } else if (outcome === "in-play") {
      result = "out";
      done = true;
    } else if (strikes >= 3) {
      result = "K";
      done = true;
    } else if (balls >= 4) {
      result = "BB";
      done = true;
    }
    pitches.push({
      n: nPitches,
      name: pitch.name,
      aim: pitch.aim,
      aim_name: locationName(pitch.aim),
      read: pitch.read,
      read_name: locationName(pitch.read),
      arrival: pitch.arrival,
      arrival_name: locationName(pitch.arrival),
      speed: pitch.speed,
      in_zone: isStrike(pitch.arrival),
      batter_action: batterAction,
      swing: batterAction === 0 ? "take" : locationName(batterAction - 1),
      outcome,
      readable: readablePitchOutcome(outcome),
      balls,
      strikes,
    });
    if (done) break;
  }
  if (!result) result = "trunc";
  return {
    pitcher,
    batter,
    seed,
    pitcher_source: pitcherPolicy ? "trained" : "scripted",
    batter_source: batterPolicy ? "trained" : "scripted",
    result,
    balls,
    strikes,
    n_pitches: nPitches,
    pitches,
  };
}

export const PITCHER_BLURB: Record<PitcherName, string> = {
  fast: "No break, speed 1.00 — batter reads the arrival.",
  curve: "Breaks down-away, speed 0.65 — batter reads the aim.",
  splitter: "Drops one row, speed 0.80 — batter reads the aim.",
  change: "No break, speed 0.45 — sluggers swing early.",
};

export const BATTER_BLURB: Record<BatterName, string> = {
  pull: "Covers inside, leaks outside.",
  push: "Covers outside, leaks inside.",
  slugging: "Power only on the heart; takes edges; early on changeups.",
  contact: "More forgiveness; swings the look (fooled by break).",
};

export function resultLabel(result: string): string {
  if (result === "K") return "K";
  if (result === "BB") return "BB";
  if (result === "hit") return "hit";
  if (result === "out") return "out";
  if (result === "trunc") return "trunc";
  return result;
}
