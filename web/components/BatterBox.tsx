"use client";

import { type PitchTrace } from "../lib/hitting";

const CELL = 58;
const GAP = 7;
const OX = 118;
const OY = 92;

function zoneXY(row: number, col: number): { x: number; y: number } {
  return { x: OX + col * (CELL + GAP), y: OY + row * (CELL + GAP) };
}

export function locationPoint(loc: number): { x: number; y: number } {
  const cx = (p: { x: number; y: number }) => ({ x: p.x + CELL / 2, y: p.y + CELL / 2 });
  if (loc >= 0 && loc < 9) {
    const row = Math.floor(loc / 3);
    const col = loc % 3;
    return cx(zoneXY(row, col));
  }
  if (loc === 9) return cx({ x: OX - CELL - GAP - 8, y: OY + 1 * (CELL + GAP) });
  if (loc === 10) return cx({ x: OX + 3 * (CELL + GAP) + 8, y: OY + 1 * (CELL + GAP) });
  if (loc === 11) return cx({ x: OX + 1 * (CELL + GAP), y: OY - CELL - GAP - 10 });
  return cx({ x: OX + 1 * (CELL + GAP), y: OY + 3 * (CELL + GAP) + 8 });
}

const ZONE_ABBR = ["HI", "HM", "HO", "MI", "♥", "MO", "LI", "LM", "LO"];

function lerp(a: number, b: number, t: number): number {
  return a + (b - a) * t;
}

type Props = {
  pitch: PitchTrace | null;
  flight: number;
  landed: boolean;
};

export function BatterBox({ pitch, flight, landed }: Props) {
  const aim = pitch ? locationPoint(pitch.aim) : null;
  const arr = pitch ? locationPoint(pitch.arrival) : null;
  const swingPt =
    pitch && pitch.batter_action > 0 ? locationPoint(pitch.batter_action - 1) : null;
  const ball = aim && arr
    ? { x: lerp(aim.x, arr.x, flight), y: lerp(aim.y, arr.y, flight) }
    : null;
  const outcome = landed && pitch ? pitch.readable : "";

  return (
    <svg className="box-svg" viewBox="0 0 440 430" role="img" aria-label="Batter's box strike zone">
      <defs>
        <radialGradient id="dirt" cx="50%" cy="40%" r="70%">
          <stop offset="0%" stopColor="#6b3a22" />
          <stop offset="100%" stopColor="#2a160e" />
        </radialGradient>
        <linearGradient id="grass" x1="0" y1="0" x2="0" y2="1">
          <stop offset="0%" stopColor="#355c32" />
          <stop offset="100%" stopColor="#1e351c" />
        </linearGradient>
      </defs>
      <rect width="440" height="430" fill="url(#grass)" rx="18" />
      <ellipse cx="220" cy="230" rx="200" ry="175" fill="url(#dirt)" opacity="0.95" />

      {/* ball pockets */}
      <Pocket loc={11} label="HIGH" pitch={pitch} landed={landed} />
      <Pocket loc={9} label="IN" pitch={pitch} landed={landed} />
      <Pocket loc={10} label="OUT" pitch={pitch} landed={landed} />
      <Pocket loc={12} label="LOW" pitch={pitch} landed={landed} />

      {Array.from({ length: 9 }, (_, i) => {
        const row = Math.floor(i / 3);
        const col = i % 3;
        const { x, y } = zoneXY(row, col);
        const isHeart = i === 4;
        const isAim = pitch?.aim === i;
        const isArr = pitch?.arrival === i;
        const isSwing = landed && pitch && pitch.batter_action - 1 === i;
        return (
          <g key={i}>
            <rect
              x={x}
              y={y}
              width={CELL}
              height={CELL}
              rx="5"
              fill={isHeart ? "#f3e6c8" : "#efe4c4"}
              stroke={isArr && landed ? "#e8c14a" : isAim ? "#7a9bb8" : "#3a2a1c"}
              strokeWidth={isArr && landed ? 3.5 : isAim ? 2.5 : 1.6}
            />
            {isSwing ? (
              <rect
                x={x + 4}
                y={y + 4}
                width={CELL - 8}
                height={CELL - 8}
                rx="3"
                fill="none"
                stroke="#8b3a1e"
                strokeWidth="2"
                strokeDasharray="4 3"
              />
            ) : null}
            <text
              x={x + CELL / 2}
              y={y + CELL / 2 + 5}
              textAnchor="middle"
              fill="#5c4630"
              fontSize="12"
              fontFamily="IBM Plex Mono, ui-monospace, monospace"
              fontWeight={isHeart ? 600 : 400}
            >
              {ZONE_ABBR[i]}
            </text>
          </g>
        );
      })}

      {/* plate */}
      <g transform="translate(183, 318)">
        <polygon
          points="8,0 66,0 74,14 37,42 0,14"
          fill="#f7f4ee"
          stroke="#2a2218"
          strokeWidth="2"
        />
        <text x="37" y="18" textAnchor="middle" fill="#6a5a48" fontSize="9" fontFamily="IBM Plex Mono, ui-monospace, monospace">
          PLATE
        </text>
      </g>

      {aim && arr && pitch && pitch.aim !== pitch.arrival ? (
        <line
          x1={aim.x}
          y1={aim.y}
          x2={arr.x}
          y2={arr.y}
          stroke="#e8c14a"
          strokeWidth="2"
          strokeDasharray="5 4"
          opacity={0.85}
        />
      ) : null}

      {swingPt && landed && pitch?.batter_action !== 0 ? (
        <text x={swingPt.x} y={swingPt.y - 28} textAnchor="middle" fill="#c45c26" fontSize="11" fontFamily="IBM Plex Mono, ui-monospace, monospace">
          swing
        </text>
      ) : null}

      {pitch?.batter_action === 0 && landed ? (
        <text x="220" y="48" textAnchor="middle" fill="#d8cbb8" fontSize="13" fontFamily="IBM Plex Mono, ui-monospace, monospace">
          take
        </text>
      ) : null}

      {ball ? (
        <g>
          <circle cx={ball.x} cy={ball.y} r="9" fill="#f5f0e6" stroke="#2a2218" strokeWidth="1.4" />
          <path
            d={`M ${ball.x - 5} ${ball.y - 3} q 5 3 10 0`}
            fill="none"
            stroke="#c45c26"
            strokeWidth="1.1"
          />
          <path
            d={`M ${ball.x - 5} ${ball.y + 3} q 5 -3 10 0`}
            fill="none"
            stroke="#c45c26"
            strokeWidth="1.1"
          />
        </g>
      ) : null}

      {outcome ? (
        <text
          x="220"
          y="412"
          textAnchor="middle"
          fill="#f3e6c8"
          fontSize="16"
          fontFamily="Fraunces, Georgia, serif"
          fontWeight="700"
        >
          {outcome.toUpperCase()}
          {pitch ? `  ·  ${pitch.outcome}` : ""}
        </text>
      ) : (
        <text x="220" y="412" textAnchor="middle" fill="#b9a48c" fontSize="12" fontFamily="IBM Plex Mono, ui-monospace, monospace">
          catcher’s view · 3×3 zone + 4 ball pockets
        </text>
      )}
    </svg>
  );
}

function Pocket({
  loc,
  label,
  pitch,
  landed,
}: {
  loc: number;
  label: string;
  pitch: PitchTrace | null;
  landed: boolean;
}) {
  const pt = locationPoint(loc);
  const hit = landed && pitch?.arrival === loc;
  const aimed = pitch?.aim === loc;
  return (
    <g>
      <rect
        x={pt.x - 28}
        y={pt.y - 22}
        width="56"
        height="44"
        rx="14"
        fill={hit ? "#4a2a18" : "#3d2418"}
        stroke={hit ? "#e8c14a" : aimed ? "#7a9bb8" : "#5a3a28"}
        strokeWidth={hit ? 3 : 1.5}
      />
      <text
        x={pt.x}
        y={pt.y + 4}
        textAnchor="middle"
        fill="#d8c4a8"
        fontSize="10"
        fontFamily="IBM Plex Mono, ui-monospace, monospace"
      >
        {label}
      </text>
    </g>
  );
}


