import golden from "../lib/golden.json";
import {
  readablePitchOutcome,
  resolveContact,
  throwPitch,
  type BatterName,
  type PitcherName,
} from "../lib/hitting";

let fail = 0;
for (const c of golden) {
  const pitch = throwPitch(c.pitcher as PitcherName, c.aim);
  const outcome = resolveContact(pitch, c.batter as BatterName, c.batter_action);
  const readable = readablePitchOutcome(outcome);
  if (
    pitch.arrival !== c.arrival ||
    pitch.read !== c.read ||
    pitch.speed !== c.speed ||
    outcome !== c.outcome ||
    readable !== c.readable
  ) {
    console.error("mismatch", c, { pitch, outcome, readable });
    fail += 1;
  }
}
if (fail) {
  console.error(`golden failed: ${fail}`);
  process.exit(1);
}
console.log(`golden ok: ${golden.length}`);
