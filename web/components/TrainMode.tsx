"use client";

import { useEffect, useState } from "react";
import { BATTERS, PITCHERS, type BatterName, type PitcherName } from "../lib/hitting";
import {
  fetchTrainStatus,
  pythonApiUrl,
  startTrain,
  stopTrain,
  type TrainStatus,
} from "../lib/api";

const empty: TrainStatus = {
  status: "idle",
  side: "",
  archetype: "",
  vs: "",
  steps: 0,
  steps_done: 0,
  log: [],
  error: "",
  policy_path: "",
  inventory: { pitchers: {}, batters: {} },
};

export function TrainMode() {
  const [side, setSide] = useState<"pitcher" | "batter">("batter");
  const [archetype, setArchetype] = useState("pull");
  const [vs, setVs] = useState("fast");
  const [steps, setSteps] = useState(4096);
  const [status, setStatus] = useState<TrainStatus>(empty);
  const [online, setOnline] = useState<boolean | null>(null);
  const [error, setError] = useState("");

  useEffect(() => {
    if (side === "pitcher") {
      if (!PITCHERS.includes(archetype as PitcherName)) setArchetype("curve");
      if (!BATTERS.includes(vs as BatterName)) setVs("slugging");
    } else {
      if (!BATTERS.includes(archetype as BatterName)) setArchetype("pull");
      if (!PITCHERS.includes(vs as PitcherName)) setVs("fast");
    }
  }, [side, archetype, vs]);

  useEffect(() => {
    let live = true;
    const tick = async () => {
      try {
        const next = await fetchTrainStatus();
        if (!live) return;
        setOnline(true);
        setStatus(next);
      } catch {
        if (!live) return;
        setOnline(false);
      }
    };
    tick();
    const id = setInterval(tick, 1200);
    return () => {
      live = false;
      clearInterval(id);
    };
  }, []);

  const names = side === "pitcher" ? PITCHERS : BATTERS;
  const vsNames = side === "pitcher" ? BATTERS : PITCHERS;
  const running = status.status === "running";
  const pct = status.steps > 0 ? Math.min(100, Math.round((status.steps_done / status.steps) * 100)) : 0;

  return (
    <div className="mode train">
      <aside className="panel">
        <h2>Train</h2>
        <p className="lede">
          Same PettingZoo AEC and tiny NumPy PPO as <code>hitting train</code>. The browser does
          not run PPO. Preview on Vercel is box viz only; start this API on your machine.
        </p>
        <p className={`api-flag ${online ? "up" : "down"}`}>
          {online === null
            ? "Checking local API…"
            : online
              ? `API up at ${pythonApiUrl()}`
              : `API down. Run hitting serve (${pythonApiUrl()}).`}
        </p>

        <fieldset className="engine">
          <legend>Side</legend>
          <label className="inline">
            <input
              type="radio"
              checked={side === "pitcher"}
              onChange={() => {
                setSide("pitcher");
                setArchetype("curve");
                setVs("slugging");
              }}
            />
            Pitcher
          </label>
          <label className="inline">
            <input
              type="radio"
              checked={side === "batter"}
              onChange={() => {
                setSide("batter");
                setArchetype("pull");
                setVs("fast");
              }}
            />
            Batter
          </label>
        </fieldset>

        <label>
          Archetype
          <select value={archetype} onChange={(e) => setArchetype(e.target.value)}>
            {names.map((name) => (
              <option key={name} value={name}>
                {name}
              </option>
            ))}
          </select>
        </label>
        <label>
          Vs (scripted / frozen other side)
          <select value={vs} onChange={(e) => setVs(e.target.value)}>
            {vsNames.map((name) => (
              <option key={name} value={name}>
                {name}
              </option>
            ))}
          </select>
        </label>
        <label>
          Steps
          <input
            type="number"
            min={256}
            step={256}
            value={steps}
            onChange={(e) => setSteps(Number(e.target.value))}
          />
        </label>

        <div className="actions">
          <button
            type="button"
            className="primary"
            disabled={!online || running}
            onClick={async () => {
              setError("");
              try {
                await startTrain({ side, archetype, vs, steps });
              } catch (err) {
                setError(err instanceof Error ? err.message : String(err));
              }
            }}
          >
            Start
          </button>
          <button
            type="button"
            disabled={!online || !running}
            onClick={async () => {
              try {
                await stopTrain();
              } catch (err) {
                setError(err instanceof Error ? err.message : String(err));
              }
            }}
          >
            Stop
          </button>
        </div>
        {error ? <p className="error">{error}</p> : null}
        {status.error ? <p className="error">{status.error}</p> : null}
      </aside>

      <section className="stage metrics">
        <div className="count">
          <span>{status.status}</span>
          <strong>
            {status.side ? `${status.side} ${status.archetype}` : "idle"}
          </strong>
          <span>
            {status.steps_done}/{status.steps || "—"}
          </span>
        </div>
        <div className="bar" aria-label="training progress">
          <div style={{ width: `${pct}%` }} />
        </div>
        <p className="hint">
          Checkpoints: <code>runs/{'{role}_{archetype}.npz'}</code>. After train, the box tab can
          load them locally; <code>hitting export-policies</code> writes{" "}
          <code>web/public/policies.json</code> for a static preview.
        </p>
        <h3>Roster checkpoints</h3>
        <ul className="inv">
          {PITCHERS.map((name) => (
            <li key={`p-${name}`}>
              pitcher {name}: {status.inventory.pitchers[name] ? "saved" : "scripted fallback"}
            </li>
          ))}
          {BATTERS.map((name) => (
            <li key={`b-${name}`}>
              batter {name}: {status.inventory.batters[name] ? "saved" : "scripted fallback"}
            </li>
          ))}
        </ul>
        <h3>Log</h3>
        <pre className="train-log">{status.log.join("\n") || "(no run yet)"}</pre>
      </section>
    </div>
  );
}
