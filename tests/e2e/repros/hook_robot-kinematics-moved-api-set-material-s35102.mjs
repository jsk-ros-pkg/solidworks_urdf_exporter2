// Replays a sequence the UI fuzzer shrank (oracle: kinematics).
// Exits 1 while the bug is there, 0 once it is fixed.
//   node tests/e2e/repros/hook_robot-kinematics-moved-api-set-material-s35102.mjs
import { replayFile } from '../fuzz.mjs';
process.exit(await replayFile(new URL('./hook_robot-kinematics-moved-api-set-material-s35102.json', import.meta.url)));
