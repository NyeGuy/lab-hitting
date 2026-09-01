"use client";

import { useEffect, useState } from "react";
import { BoxMode } from "../components/BoxMode";
import { TrainMode } from "../components/TrainMode";
import { loadPolicies } from "../lib/api";
import type { PolicyFile } from "../lib/hitting";

export default function HomePage() {
  const [tab, setTab] = useState<"box" | "train">("box");
  const [policies, setPolicies] = useState<PolicyFile>({ pitchers: {}, batters: {} });

  useEffect(() => {
    loadPolicies().then(setPolicies);
  }, [tab]);

  return (
    <main>
      <header className="top">
        <div>
          <p className="kicker">lab-hitting</p>
          <h1>Cage view</h1>
        </div>
        <nav className="tabs" aria-label="Modes">
          <button type="button" className={tab === "box" ? "on" : ""} onClick={() => setTab("box")}>
            Batter’s box
          </button>
          <button
            type="button"
            className={tab === "train" ? "on" : ""}
            onClick={() => setTab("train")}
          >
            Train
          </button>
        </nav>
      </header>
      {tab === "box" ? <BoxMode policies={policies} /> : <TrainMode />}
    </main>
  );
}
