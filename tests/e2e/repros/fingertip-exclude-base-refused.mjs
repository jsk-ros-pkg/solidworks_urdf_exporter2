// Replays a sequence the UI fuzzer shrank (oracle: http).
// Exits 1 while the bug is there, 0 once it is fixed.
//   node tests/e2e/repros/fingertip-exclude-base-refused.mjs
import { replayFile } from '../fuzz.mjs';
process.exit(await replayFile(new URL('./fingertip-exclude-base-refused.json', import.meta.url)));
