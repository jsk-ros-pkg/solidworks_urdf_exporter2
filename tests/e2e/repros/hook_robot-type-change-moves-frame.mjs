// Replays a sequence the UI fuzzer shrank (oracle: kinematics).
// Exits 1 while the bug is there, 0 once it is fixed.
//   node tests/e2e/repros/hook_robot-type-change-moves-frame.mjs
import { replayFile } from '../fuzz.mjs';
process.exit(await replayFile(new URL('./hook_robot-type-change-moves-frame.json', import.meta.url)));
