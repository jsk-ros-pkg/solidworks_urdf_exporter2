// Replays a sequence the UI fuzzer shrank (oracle: persist).
// Exits 1 while the bug is there, 0 once it is fixed.
//   node tests/e2e/repros/fingertip-mass-only-on-frame-only.mjs
import { replayFile } from '../fuzz.mjs';
process.exit(await replayFile(new URL('./fingertip-mass-only-on-frame-only.json', import.meta.url)));
