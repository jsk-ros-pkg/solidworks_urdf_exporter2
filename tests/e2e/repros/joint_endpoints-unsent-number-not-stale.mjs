// Replays a sequence the UI fuzzer shrank (oracle: stale): a number typed in the joint
// panel and not applied stays there after another edit; a fresh load has none.
// Exits 1 while the oracle counts it as stale, 0 once it is fixed.
//   node tests/e2e/repros/joint_endpoints-unsent-number-not-stale.mjs
import { replayFile } from '../fuzz.mjs';
process.exit(await replayFile(new URL('./joint_endpoints-unsent-number-not-stale.json', import.meta.url)));
