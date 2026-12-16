// ---- editor text size: the long-standing sizes, or larger ones -------------
// style.css sizes the panel text from its --text-* variables, so this only
// sets data-text-size="large" on <html> (style.css then swaps their values).
// The choice is remembered like the display language; ?textsize=large or
// ?textsize=default in the URL wins and is remembered (deep links, tests).
(() => {
  const KEY = 'sw2robot.textSize';
  const SIZES = ['default', 'large'];
  const isSize = size => SIZES.includes(size);

  function detectSize() {
    const q = new URLSearchParams(location.search).get('textsize');
    if (isSize(q)) { return q; }
    const saved = localStorage.getItem(KEY);
    return isSize(saved) ? saved : 'default';
  }

  const button = document.getElementById('textsize');

  function setTextSize(size) {
    if (!isSize(size)) { return; }
    localStorage.setItem(KEY, size);
    const large = size === 'large';
    if (large) {
      document.documentElement.dataset.textSize = 'large';
    } else {
      delete document.documentElement.dataset.textSize;
    }
    button?.classList.toggle('active', large);
    button?.setAttribute('aria-pressed', String(large));
  }
  window.setTextSize = setTextSize;

  setTextSize(detectSize());
  button?.addEventListener('click', () => setTextSize(
    document.documentElement.dataset.textSize === 'large' ? 'default' : 'large'));
})();
