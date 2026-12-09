// Replays a sequence the UI fuzzer found (oracle: kinematics).
// Exits 1 while the bug is there, 0 once it is fixed.
//   node tests/e2e/repros/quadruped-root-rotate-then-rename.mjs
import { replayFile } from '../fuzz.mjs';
process.exit(await replayFile(new URL('./quadruped-root-rotate-then-rename.json', import.meta.url)));
