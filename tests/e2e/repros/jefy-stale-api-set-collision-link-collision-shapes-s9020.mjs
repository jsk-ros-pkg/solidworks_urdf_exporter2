// Replays a sequence the UI fuzzer shrank (oracle: stale).
// Exits 1 while the bug is there, 0 once it is fixed.
//   node tests/e2e/repros/jefy-stale-api-set-collision-link-collision-shapes-s9020.mjs
import { replayFile } from '../fuzz.mjs';
process.exit(await replayFile(new URL('./jefy-stale-api-set-collision-link-collision-shapes-s9020.json', import.meta.url)));
