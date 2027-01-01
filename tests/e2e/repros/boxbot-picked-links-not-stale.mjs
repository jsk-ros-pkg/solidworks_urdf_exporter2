// Replays a sequence the UI fuzzer shrank (oracle: stale): links picked together stay
// highlighted after a redo; a fresh load has nothing picked.
// Exits 1 while the oracle counts it as stale, 0 once it is fixed.
//   node tests/e2e/repros/boxbot-picked-links-not-stale.mjs
import { replayFile } from '../fuzz.mjs';
process.exit(await replayFile(new URL('./boxbot-picked-links-not-stale.json', import.meta.url)));
