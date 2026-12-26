// ---- rebuild a panel that is open without moving the user -----------------
// The one rule: a panel an edit repaints stays where the user left it -- its
// scroll positions (its own, its scrolling children's and the panels around
// it), the focused control and the rows / details that were opened.  A panel
// the user opens anew does not go through here and starts at its top.
//
// Every place that rebuilds an open panel calls keepPanelState (or
// replacePanel) instead of keeping its own copy of any of this.
//
// The rebuilt elements are new, so the old ones are found again by what they
// are: tag, id, classes, name and data-* attributes, then their index among
// the elements alike.  When the row the user was at is gone after the edit,
// the same kind of element at the nearest index the new list still has is
// used; a scroll position past the new end is clamped by the browser.
// A panel that holds several views (a list and a preview, one link or
// another) names the one it shows in `data-panel-view`; a rebuild that ends on
// another view is the user opening that view anew, so only the scroll of the
// panels around it is kept.
// An element that should keep a shown/hidden state across a rebuild (a row
// that opens on click) carries `data-panel-toggle`; <details> keep `open`.

function exactKey(el) {
  const data = [...el.attributes]
    .filter(a => a.name.startsWith('data-') && a.name !== 'data-panel-toggle')
    .map(a => `${a.name}=${a.value}`).sort().join('&');
  return `${looseKey(el)}#${el.id}|${el.getAttribute('name') ?? ''}|${data}`;
}

function looseKey(el) {
  return `${el.tagName}.${[...el.classList].sort().join('.')}`;
}

// the panel's elements by their key, each list in document order.  Made in one
// pass: a list of some hundred links has thousands of elements, and looking
// each of them up by a search of its own makes every edit wait
function elementsByKey(panel) {
  const exact = new Map();
  const loose = new Map();
  const add = (map, key, el) => {
    const same = map.get(key);
    if (same) { same.push(el); } else { map.set(key, [el]); }
  };
  for (const el of panel.querySelectorAll('*')) {
    add(exact, exactKey(el), el);
    add(loose, looseKey(el), el);
  }
  return { exact, loose };
}

// every element's index among the elements with its key
function placesByElement(byKey) {
  const places = new Map();
  for (const [key, same] of byKey) {
    same.forEach((el, index) => places.set(el, { key, index }));
  }
  return places;
}

// both the exact place and the kind of element, so a row that is gone falls
// back to its nearest neighbour of the same kind
function resolve(elements, { exact, loose }) {
  const same = elements.loose.get(loose.key) ?? [];
  return elements.exact.get(exact.key)?.[exact.index]
    ?? same[Math.min(loose.index, same.length - 1)] ?? null;
}

function capture(panel) {
  const outer = [];
  for (let el = panel; el; el = el.parentElement) {
    outer.push([el, el.scrollTop, el.scrollLeft]);
  }
  const elements = elementsByKey(panel);
  const exact = placesByElement(elements.exact);
  const loose = placesByElement(elements.loose);
  const address = el => ({ exact: exact.get(el), loose: loose.get(el) });
  const inner = [];
  const toggles = [];
  for (const el of panel.querySelectorAll('*')) {
    if (el.scrollTop || el.scrollLeft) {
      inner.push([address(el), el.scrollTop, el.scrollLeft]);
    }
    if (el.tagName === 'DETAILS') {
      toggles.push([exact.get(el), 'open', el.open]);
    } else if (el.hasAttribute('data-panel-toggle')) {
      toggles.push([exact.get(el), 'hidden', el.hidden]);
    }
  }
  const active = document.activeElement;
  let focus = null;
  if (active && active !== panel && panel.contains(active)) {
    let sel = null;
    try {
      sel = [active.selectionStart, active.selectionEnd];
    } catch (e) {
      // number inputs throw InvalidStateError: they have no caret to keep
      if (!(e instanceof DOMException)) { throw e; }
    }
    focus = { addr: address(active), sel };
  }
  return { outer, inner, toggles, focus };
}

function restore(panel, saved) {
  const elements = elementsByKey(panel);
  for (const [{ key, index }, prop, value] of saved.toggles) {
    const el = elements.exact.get(key)?.[index];
    if (el) { el[prop] = value; }
  }
  if (saved.focus) {
    const el = resolve(elements, saved.focus.addr);
    if (el) {
      el.focus({ preventScroll: true });
      const [start, end] = saved.focus.sel ?? [];
      if (start != null && typeof el.setSelectionRange === 'function') {
        try {
          el.setSelectionRange(start, end);
        } catch (e) {
          if (!(e instanceof DOMException)) { throw e; }
        }
      }
    }
  }
  for (const [addr, top, left] of saved.inner) {
    const el = resolve(elements, addr);
    if (el) { el.scrollTop = top; el.scrollLeft = left; }
  }
  for (const [el, top, left] of saved.outer) {
    if (el.scrollTop !== top) { el.scrollTop = top; }
    if (el.scrollLeft !== left) { el.scrollLeft = left; }
  }
}

// run `rebuild` (which redraws `panel`'s contents, synchronously) and put the
// user back where they were; returns what `rebuild` returns
export function keepPanelState(panel, rebuild) {
  const saved = capture(panel);
  const view = panel.dataset.panelView;
  const out = rebuild();
  if (panel.dataset.panelView !== view) {
    saved.inner = []; saved.toggles = []; saved.focus = null;
  }
  restore(panel, saved);
  return out;
}

// replace `panel`'s contents with `nodes`, keeping the user's place
export function replacePanel(panel, ...nodes) {
  keepPanelState(panel, () => panel.replaceChildren(...nodes));
}
