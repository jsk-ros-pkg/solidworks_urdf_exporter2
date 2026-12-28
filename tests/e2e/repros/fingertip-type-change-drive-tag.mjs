// Replays a sequence the UI fuzzer found (oracle: stale).
// Exits 1 while the bug is there, 0 once it is fixed.
//   node tests/e2e/repros/fingertip-type-change-drive-tag.mjs
import { replayFile } from '../fuzz.mjs';
process.exit(await replayFile(new URL('./fingertip-type-change-drive-tag.json', import.meta.url)));
