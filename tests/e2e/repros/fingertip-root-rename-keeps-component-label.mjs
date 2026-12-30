// Replays a sequence the UI fuzzer found (oracle: stale).
// Exits 1 while the bug is there, 0 once it is fixed.
//   node tests/e2e/repros/fingertip-root-rename-keeps-component-label.mjs
import { replayFile } from '../fuzz.mjs';
process.exit(await replayFile(new URL('./fingertip-root-rename-keeps-component-label.json', import.meta.url)));
