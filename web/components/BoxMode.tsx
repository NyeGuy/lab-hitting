"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import {
  BATTERS,
  BATTER_BLURB,
  PITCHERS,
  PITCHER_BLURB,
  playAtBat,
  type AtBatTrace,
  type BatterName,
  type PitcherName,
  type PitchTrace,
  type PolicyFile,
} from "../lib/hitting";
import { fetchLocalAtBat, fetchRoster, pythonApiUrl } from "../lib/api";
import { BatterBox } from "./BatterBox";

type Engine = "browser" | "python";

function durationMs(speed: number): number {
  return Math.round(220 + (1.05 - speed) * 700);
}

export function BoxMode({ policies }: { policies: PolicyFile }) {
  const [pitcher, setPitcher] = useState<PitcherName>("fast");
  const [batter, setBatter] = useState<BatterName>("contact");
  const [seed, setSeed] = useState(0);
  const [engine, setEngine] = useState<Engine>("browser");
  const [pythonUp, setPythonUp] = useState(false);
  const [inventory, setInventory] = useState({
    pitchers: {} as Record<string, boolean>,
    batters: {} as Record<string, boolean>,
  });
  const [trace, setTrace] = useState<AtBatTrace | null>(null);
  const [index, setIndex] = useState(-1);
  const [flight, setFlight] = useState(0);
  const [landed, setLanded] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const cancel = useRef(false);

  const pTrained = Boolean(policies.pitchers[pitcher]) || Boolean(inventory.pitchers[pitcher]);
  const bTrained = Boolean(policies.batters[batter]) || Boolean(inventory.batters[batter]);

  useEffect(() => {
    let live = true;
    fetchRoster()
      .then((r) => {
        if (!live) return;
        setPythonUp(true);
        setInventory(r.inventory);
      })
      .catch(() => {
        if (!live) return;
        setPythonUp(false);
      });
    return () => {
      live = false;
    };
  }, []);

  useEffect(() => {
    cancel.current = true;
    setTrace(null);
    setIndex(-1);
    setFlight(0);
    setLanded(false);
    setError("");
  }, [pitcher, batter, engine]);

  const current: PitchTrace | null = trace && index >= 0 ? trace.pitches[index] ?? null : null;

  const animatePitch = useCallback(async (p: PitchTrace) => {
    setLanded(false);
    setFlight(0);
    const ms = durationMs(p.speed);
    const t0 = performance.now();
    await new Promise<void>((resolve) => {
      const tick = (now: number) => {
        if (cancel.current) {
          resolve();
          return;
        }
        const t = Math.min(1, (now - t0) / ms);
        setFlight(t);
        if (t < 1) requestAnimationFrame(tick);
        else resolve();
      };
      requestAnimationFrame(tick);
    });
    setFlight(1);
    setLanded(true);
  }, []);

  const run = useCallback(
    async (mode: "ab" | "pitch") => {
      cancel.current = false;
      setBusy(true);
      setError("");
      try {
        let next: AtBatTrace;
        if (engine === "python") {
          next = await fetchLocalAtBat({ pitcher, batter, seed });
        } else {
          next = playAtBat({
            pitcher,
            batter,
            seed,
            pitcherPolicy: policies.pitchers[pitcher] ?? null,
            batterPolicy: policies.batters[batter] ?? null,
          });
        }
        setTrace(next);
        if (mode === "pitch") {
          setIndex(0);
          if (next.pitches[0]) await animatePitch(next.pitches[0]);
        } else {
          for (let i = 0; i < next.pitches.length; i++) {
            if (cancel.current) break;
            setIndex(i);
            await animatePitch(next.pitches[i]);
            await new Promise((r) => setTimeout(r, 280));
          }
        }
      } catch (err) {
        setError(err instanceof Error ? err.message : String(err));
      } finally {
        setBusy(false);
      }
    },
    [animatePitch, batter, engine, pitcher, policies, seed],
  );

  const nextPitch = async () => {
    if (!trace) {
      await run("pitch");
      return;
    }
    const n = index + 1;
    if (n >= trace.pitches.length) return;
    setBusy(true);
    setIndex(n);
    await animatePitch(trace.pitches[n]);
    setBusy(false);
  };

  return (
    <div className="mode">
      <aside className="panel">
        <h2>Batter’s box</h2>
        <p className="lede">
          Pick a pitcher and a batter. Trained checkpoints load when they exist; otherwise the
          scripted archetype throws and swings.
        </p>

        <label>
          Pitcher
          <select value={pitcher} onChange={(e) => setPitcher(e.target.value as PitcherName)}>
            {PITCHERS.map((name) => (
              <option key={name} value={name}>
                {name}
                {policies.pitchers[name] || inventory.pitchers[name] ? " · trained" : " · scripted"}
              </option>
            ))}
          </select>
        </label>
        <p className="blurb">{PITCHER_BLURB[pitcher]}</p>
        <span className={pTrained ? "pill trained" : "pill scripted"}>
          {pTrained ? "trained policy" : "scripted fallback"}
        </span>

        <label>
          Batter
          <select value={batter} onChange={(e) => setBatter(e.target.value as BatterName)}>
            {BATTERS.map((name) => (
              <option key={name} value={name}>
                {name}
                {policies.batters[name] || inventory.batters[name] ? " · trained" : " · scripted"}
              </option>
            ))}
          </select>
        </label>
        <p className="blurb">{BATTER_BLURB[batter]}</p>
        <span className={bTrained ? "pill trained" : "pill scripted"}>
          {bTrained ? "trained policy" : "scripted fallback"}
        </span>

        <label>
          Seed
          <input
            type="number"
            value={seed}
            onChange={(e) => setSeed(Number(e.target.value))}
          />
        </label>

        <fieldset className="engine">
          <legend>Engine</legend>
          <label className="inline">
            <input
              type="radio"
              checked={engine === "browser"}
              onChange={() => setEngine("browser")}
            />
            Browser (playable here)
          </label>
          <label className="inline">
            <input
              type="radio"
              checked={engine === "python"}
              onChange={() => setEngine("python")}
              disabled={!pythonUp}
            />
            Local Python API {pythonUp ? "" : `(off — ${pythonApiUrl()})`}
          </label>
        </fieldset>

        <div className="actions">
          <button type="button" className="primary" disabled={busy} onClick={() => run("ab")}>
            Play at-bat
          </button>
          <button type="button" disabled={busy} onClick={nextPitch}>
            {trace ? "Next pitch" : "One pitch"}
          </button>
          <button
            type="button"
            disabled={busy}
            onClick={() => {
              cancel.current = true;
              setTrace(null);
              setIndex(-1);
              setFlight(0);
              setLanded(false);
              setSeed((s) => s + 1);
            }}
          >
            Reset
          </button>
        </div>
        {error ? <p className="error">{error}</p> : null}
      </aside>

      <section className="stage">
        <div className="count">
          <span>
            {pitcher} vs {batter}
          </span>
          <strong>
            {current ? `${current.balls}–${current.strikes}` : "0–0"}
          </strong>
          <span>
            {trace?.result ? `result ${trace.result}` : current ? `pitch ${current.n}` : "ready"}
          </span>
        </div>
        <BatterBox pitch={current} flight={flight} landed={landed} />
        <ol className="log">
          {(trace?.pitches ?? []).map((p, i) => (
            <li key={p.n} className={i === index ? "on" : ""}>
              {p.n}. {p.name} aim {p.aim_name} → {p.arrival_name} · {p.swing} · {p.readable}
              <span className="count-mini">
                {p.balls}-{p.strikes}
              </span>
            </li>
          ))}
        </ol>
      </section>
    </div>
  );
}
