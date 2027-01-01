// Replays a sequence the UI fuzzer shrank (oracle: undo).
// Exits 1 while the bug is there, 0 once it is fixed.
//   node tests/e2e/repros/jefy-undo-undo-bytes-api-set-material-s34806.mjs
import { replayFile } from '../fuzz.mjs';
process.exit(await replayFile(new URL('./jefy-undo-undo-bytes-api-set-material-s34806.json', import.meta.url)));
