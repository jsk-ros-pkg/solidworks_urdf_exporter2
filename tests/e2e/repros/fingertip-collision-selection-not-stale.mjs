// Replays a sequence the UI fuzzer found (oracle: stale): adding a collision
// primitive selects it, which is session state a fresh load does not show.
// Exits 1 while the oracle counts it as stale, 0 once it is fixed.
//   node tests/e2e/repros/fingertip-collision-selection-not-stale.mjs
import { replayFile } from '../fuzz.mjs';
process.exit(await replayFile(new URL('./fingertip-collision-selection-not-stale.json', import.meta.url)));
