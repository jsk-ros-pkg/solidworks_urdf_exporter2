// Replays a sequence the UI fuzzer shrank (oracle: kinematics).
// Exits 1 while the bug is there, 0 once it is fixed.
//   node tests/e2e/repros/quadruped-kinematics-moved-api-set-frame-only-s34701.mjs
import { replayFile } from '../fuzz.mjs';
process.exit(await replayFile(new URL('./quadruped-kinematics-moved-api-set-frame-only-s34701.json', import.meta.url)));
