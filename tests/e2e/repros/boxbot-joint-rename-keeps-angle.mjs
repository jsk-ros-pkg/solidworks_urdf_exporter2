// Replays a sequence the UI fuzzer shrank (oracle: kinematics).
// Exits 1 while the bug is there, 0 once it is fixed.
//   node tests/e2e/repros/boxbot-joint-rename-keeps-angle.mjs
import { replayFile } from '../fuzz.mjs';
process.exit(await replayFile(new URL('./boxbot-joint-rename-keeps-angle.json', import.meta.url)));
