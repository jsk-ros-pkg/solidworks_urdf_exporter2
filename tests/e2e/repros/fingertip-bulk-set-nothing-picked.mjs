// Replays a sequence the UI fuzzer found (oracle: page).
// Exits 1 while the bug is there, 0 once it is fixed.
//   node tests/e2e/repros/fingertip-bulk-set-nothing-picked.mjs
import { replayFile } from '../fuzz.mjs';
process.exit(await replayFile(new URL('./fingertip-bulk-set-nothing-picked.json', import.meta.url)));
