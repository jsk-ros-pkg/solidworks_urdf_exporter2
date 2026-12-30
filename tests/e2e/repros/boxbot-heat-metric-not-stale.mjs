// Replays a sequence the UI fuzzer shrank (oracle: stale): the heat view's
// metric picked in its legend is view state a fresh load does not keep.
// Exits 1 while the oracle counts it as stale, 0 once it is fixed.
//   node tests/e2e/repros/boxbot-heat-metric-not-stale.mjs
import { replayFile } from '../fuzz.mjs';
process.exit(await replayFile(new URL('./boxbot-heat-metric-not-stale.json', import.meta.url)));
