/**
 * Hover help: one small box of explanation, shared by the whole app.
 *
 *   tip(node, 'What this is.')          text, a node, or a function that returns either,
 *                                       called each time the tip is about to show
 *   h('th', { 'data-tip': 'What…' })    the same for plain text, as an attribute
 *
 * The tip shows after the pointer has rested on the element for a moment, at once
 * when the element takes the keyboard focus, and on a tap on a touch screen. Esc, a
 * press, a scroll, or moving away hides it. While it shows, the element points to it
 * with aria-describedby, so a screen reader reads it after the element's own name.
 *
 * A tip explains; it never holds the only way to do something. An element that is
 * not a control can be given the keyboard focus with `term()` so that its tip can be
 * read without a mouse.
 */

const HOVER_MS = 300;
/** Distance kept from the element and from the edges of the window, in pixels. */
const GAP = 8;

/** Tips given as a node or a function; plain text lives in the attribute itself. */
const contents = new WeakMap();

let box = null;
let shownFor = null;
let describedBefore = null;
let timer = 0;
/**
 * Whether the last thing the user did was press a key rather than a pointer.
 * `:focus-visible` alone does not say that the keyboard brought the focus: Safari
 * matches it on a list (`select`) that was clicked, and on whatever a script then
 * gives the focus to. Without this check the tip of such a list would show on
 * the click, behind the open list, and again once a choice is made.
 */
let byKeyboard = false;

/** The element has the focus and the keyboard put it there. */
const keyboardFocused = (element) => byKeyboard && element === document.activeElement && element.matches(':focus-visible');

function build() {
  box = document.createElement('div');
  box.id = 'tip';
  box.className = 'tip';
  box.setAttribute('role', 'tooltip');
  box.hidden = true;
  document.body.append(box);
}

/** What an element's tip says now: text, a node, or nothing. */
function contentOf(element) {
  const given = contents.get(element) ?? element.getAttribute('data-tip');
  const content = typeof given === 'function' ? given() : given;
  return content === '' ? null : content ?? null;
}

function hide() {
  clearTimeout(timer);
  if (!shownFor) return;
  if (describedBefore) shownFor.setAttribute('aria-describedby', describedBefore);
  else shownFor.removeAttribute('aria-describedby');
  shownFor = null;
  box.hidden = true;
}

/** Put the box under the element, or above it where there is no room below, and inside the window. */
function place(element) {
  const at = element.getBoundingClientRect();
  const { offsetWidth: width, offsetHeight: height } = box;
  const { clientWidth, clientHeight } = document.documentElement;
  const left = Math.min(Math.max(GAP, at.left + at.width / 2 - width / 2), clientWidth - width - GAP);
  const below = at.bottom + GAP;
  const top = below + height <= clientHeight - GAP || at.top - GAP - height < GAP ? below : at.top - GAP - height;
  box.style.left = `${Math.max(GAP, left)}px`;
  box.style.top = `${Math.max(GAP, Math.min(top, clientHeight - height - GAP))}px`;
}

function show(element) {
  clearTimeout(timer);
  if (shownFor === element) return;
  hide();
  if (!element.isConnected) return;
  const content = contentOf(element);
  if (content === null) return;
  if (!box) build();
  box.replaceChildren(content);
  box.hidden = false;
  place(element);
  shownFor = element;
  describedBefore = element.getAttribute('aria-describedby');
  element.setAttribute('aria-describedby', describedBefore ? `${describedBefore} tip` : 'tip');
}

const tipped = (target) => (target instanceof Element ? target.closest('[data-tip]') : null);

document.addEventListener('pointerover', (event) => {
  // A touch is handled on pointerdown (below); the hover it also fires is ignored.
  if (event.pointerType === 'touch') return;
  const element = tipped(event.target);
  if (element === shownFor) return;
  hide();
  if (element) timer = setTimeout(() => show(element), HOVER_MS);
});
document.addEventListener('pointerout', (event) => {
  if (event.pointerType === 'touch') return;
  const element = tipped(event.target);
  // Moving between the parts of one element is not leaving it.
  if (element && element.contains(event.relatedTarget)) return;
  // A tip shown for keyboard focus stays while the element has the focus.
  if (shownFor && keyboardFocused(shownFor)) return;
  hide();
});
document.addEventListener('pointerdown', (event) => {
  byKeyboard = false;
  const element = tipped(event.target);
  if (event.pointerType === 'touch' && element && element !== shownFor) show(element);
  else hide();
}, true);
document.addEventListener('focusin', (event) => {
  const element = tipped(event.target);
  // Only the keyboard's focus: a click has the pointer's own timing.
  if (element && keyboardFocused(event.target)) show(element);
});
document.addEventListener('focusout', hide);
// In the capture phase, so that it is known before the key moves the focus.
document.addEventListener('keydown', (event) => {
  byKeyboard = true;
  if (event.key === 'Escape') hide();
}, true);
document.addEventListener('scroll', hide, true);
window.addEventListener('resize', hide);
window.addEventListener('hashchange', hide);

/**
 * Give an element a tip.
 * @template {Element} T
 * @param {T} node
 * @param {string|Node|(() => string|Node|null)|null|undefined|false} content  A falsy value leaves the element without a tip.
 * @returns {T} The element, so the call can wrap the expression that builds it.
 */
export function tip(node, content) {
  if (content === null || content === undefined || content === false || content === '') {
    contents.delete(node);
    node.removeAttribute('data-tip');
    return node;
  }
  if (typeof content === 'string') {
    contents.delete(node);
    node.setAttribute('data-tip', content);
  } else {
    contents.set(node, content);
    node.setAttribute('data-tip', '');
  }
  return node;
}

/**
 * A word or name that is explained by its tip: it can be reached with the Tab key,
 * so the explanation is there for keyboard users too.
 * @param {string} text
 * @param {Parameters<typeof tip>[1]} content
 * @param {string} [tag]
 */
export function term(text, content, tag = 'span') {
  const node = document.createElement(tag);
  node.className = 'term';
  node.textContent = text;
  if (content) node.tabIndex = 0;
  return tip(node, content);
}

/** Several paragraphs as one tip. Empty entries are skipped; with none left there is no tip. */
export function tipLines(...lines) {
  const kept = lines.flat().filter(Boolean);
  if (kept.length === 0) return null;
  const node = document.createElement('div');
  for (const line of kept) {
    const paragraph = document.createElement('p');
    paragraph.textContent = line;
    node.append(paragraph);
  }
  return node;
}
