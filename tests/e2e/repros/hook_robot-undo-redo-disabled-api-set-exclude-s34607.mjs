// Replays a sequence the UI fuzzer shrank (oracle: undo).
// Exits 1 while the bug is there, 0 once it is fixed.
//   node tests/e2e/repros/hook_robot-undo-redo-disabled-api-set-exclude-s34607.mjs
import { replayFile } from '../fuzz.mjs';
process.exit(await replayFile(new URL('./hook_robot-undo-redo-disabled-api-set-exclude-s34607.json', import.meta.url)));
