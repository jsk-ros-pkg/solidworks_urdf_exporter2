// Replays a sequence the UI fuzzer shrank (oracle: undo).
// Exits 1 while the bug is there, 0 once it is fixed.
//   node tests/e2e/repros/fingertip-acknowledge-all-one-undo.mjs
import { replayFile } from '../fuzz.mjs';
process.exit(await replayFile(new URL('./fingertip-acknowledge-all-one-undo.json', import.meta.url)));
