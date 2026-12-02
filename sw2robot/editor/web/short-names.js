// Short display forms for expanded-model names.
//
// A link of the expanded model is named by its CAD path joined with '__'
// (`body_servo_krs_1__KRS3300_4__small_diameter_hornB_1`), and a joint by its
// parent link's name, '__', its child link's name.  Shown in full they run to
// a hundred characters, so the sub-assembly card shows a short form instead:
// a link keeps its last path segment(s), a joint becomes
// `<last shared segment>: <parent tail> → <child tail>`.  More segments are
// kept until every name of the set has its own short form.  Only the display
// changes: the full name stays the value sent to the server, and the caller
// puts it in a title tooltip.
//
// Dependency-free on purpose, so a unit check can import it in plain node.

const SEP = '__';

// split a joint name back into its parent and child link paths: the child
// path starts where the parent path's first segment comes round again
function splitJoint(segs) {
  for (let k = 1; k < segs.length; k += 1) {
    if (segs[k] === segs[0]) { return [segs.slice(0, k), segs.slice(k)]; }
  }
  return null;
}

function tail(segs, n) {
  return segs.slice(Math.max(0, segs.length - n)).join('/');
}

// the short form of one name keeping `level` trailing segments (1 = fewest);
// null once `level` keeps every segment, i.e. no shorter form is left
function shortForm(full, level) {
  const segs = full.split(SEP);
  if (segs.length < 2) { return null; }
  const joint = splitJoint(segs);
  if (!joint) {
    return level >= segs.length ? null : tail(segs, level);
  }
  const [parent, child] = joint;
  let shared = 0;
  while (shared < Math.min(parent.length, child.length) - 1
         && parent[shared] === child[shared]) {
    shared += 1;
  }
  const p = parent.slice(shared);
  const c = child.slice(shared);
  if (level > Math.max(p.length, c.length)) { return null; }
  const head = shared ? `${parent[shared - 1]}: ` : '';
  return `${head}${tail(p, level)} → ${tail(c, level)}`;
}

/**
 * Map every name of a set to a short display form, unique within the set.
 *
 * Names without the '__' separator are kept as they are.  Names whose short
 * forms collide get more segments until they differ; one that cannot be told
 * apart that way is shown in full.
 *
 * @param {Iterable<string>} names  the names shown together (one list).
 * @returns {Map<string, string>}   full name -> display name.
 */
export function shortNames(names) {
  const unique = [...new Set([...names].filter(n => typeof n === 'string'))];
  const level = new Map(unique.map(n => [n, 1]));
  const out = new Map();
  for (let round = 0; round < 64; round += 1) {
    out.clear();
    for (const n of unique) {
      out.set(n, shortForm(n, level.get(n)) ?? n);
    }
    const byShort = new Map();
    for (const n of unique) {
      const s = out.get(n);
      if (!byShort.has(s)) { byShort.set(s, []); }
      byShort.get(s).push(n);
    }
    let grew = false;
    for (const group of byShort.values()) {
      if (group.length < 2) { continue; }
      for (const n of group) {
        if (out.get(n) !== n) { level.set(n, level.get(n) + 1); grew = true; }
      }
    }
    if (!grew) { break; }
  }
  return out;
}

/**
 * Collect every expanded-model name ('__'-joined string) inside a payload.
 *
 * @param {object} payload  any JSON value, e.g. a /api/collapse_preview reply.
 * @returns {Set<string>}
 */
export function expandedNamesIn(payload) {
  const found = new Set();
  const walk = v => {
    if (typeof v === 'string') {
      if (v.includes(SEP)) { found.add(v); }
    } else if (Array.isArray(v)) {
      v.forEach(walk);
    } else if (v && typeof v === 'object') {
      Object.values(v).forEach(walk);
    }
  };
  walk(payload);
  return found;
}
