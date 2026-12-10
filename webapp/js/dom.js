/**
 * Building the page.
 *
 * Everything on screen is made with `h`, which only ever sets text and attributes.
 * Patient names, notes and file names therefore reach the page as text and can
 * never be read by the browser as markup.
 */

import { display } from './store.js';
import { tip } from './tip.js';

/**
 * Create an element.
 *
 * @param {string} tag
 * @param {Object<string, *>|null} [props]  `class`, `for` and `dataset` are handled by
 *   name; a key starting with "on" adds a listener (`onclick`, `oninput`); a key that
 *   is a property of the element is assigned (`value`, `checked`, `disabled`);
 *   anything else becomes an attribute (`aria-label`, `role`). Null, undefined and
 *   false are skipped.
 * @param {...*} children  Nodes, text, numbers, or arrays of those; null and false are skipped.
 * @returns {HTMLElement}
 */
export function h(tag, props, ...children) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(props ?? {})) {
    if (value === null || value === undefined || value === false) continue;
    if (key === 'class') node.className = value;
    else if (key === 'for') node.htmlFor = value;
    else if (key === 'dataset') Object.assign(node.dataset, value);
    else if (key.startsWith('on')) node.addEventListener(key.slice(2), value);
    // The list of suggestions of a text box can be read as a property but only set as an attribute.
    else if (key in node && key !== 'list') node[key] = value;
    else node.setAttribute(key, value === true ? '' : value);
  }
  append(node, children);
  return node;
}

function append(node, children) {
  for (const child of children.flat(Infinity)) {
    if (child === null || child === undefined || child === false) continue;
    node.append(child instanceof Node ? child : String(child));
  }
}

/** Replace everything inside `node` with `children`. */
export function replace(node, ...children) {
  node.replaceChildren();
  append(node, children);
  return node;
}

/**
 * A line of text that opens to show more when selected. Built on the browser's own
 * details element, so it works with the keyboard and with screen readers.
 * @param {string} summary
 * @param {*} content
 * @param {object} [options]
 * @param {boolean} [options.open]  Whether it starts open.
 * @param {(open: boolean) => void} [options.onToggle]  The user opened or closed it.
 */
export function disclosure(summary, content, { open = false, onToggle } = {}) {
  const details = h('details', { class: 'disclosure', open,
    // The browser also reports the state the element was created in; only a change is passed on.
    ontoggle: () => {
      if (details.open === open) return;
      open = details.open;
      onToggle?.(open);
    } },
  h('summary', null, summary), h('div', { class: 'disclosure__body' }, content));
  return details;
}

/**
 * A button that opens a small panel under itself: options of a view, or its key.
 * The panel closes on Esc and on a press anywhere else.
 * @param {*} label              What the button says.
 * @param {*} content            What the panel holds.
 * @param {object} [options]
 * @param {string} [options.tipText]  Hover help for the button.
 * @param {'left'|'right'} [options.align]  Which edge of the button the panel lines up with.
 * @param {string} [options.name]  The button's name for screen readers, where its label does not say enough.
 */
export function popover(label, content, { tipText, align = 'right', name } = {}) {
  const outside = (event) => {
    if (!details.isConnected || !details.contains(event.target)) close();
  };
  const escape = (event) => {
    if (event.key !== 'Escape') return;
    close();
    summary.focus();
  };
  function close() {
    details.open = false;
    document.removeEventListener('pointerdown', outside, true);
    document.removeEventListener('keydown', escape);
  }
  const body = h('div', { class: 'popover__body' }, content);
  const summary = tip(h('summary', { class: 'button button--small popover__button', 'aria-label': name }, label), tipText);
  const details = h('details', { class: `popover popover--${align}`,
    ontoggle: () => {
      if (!details.open) return;
      document.addEventListener('pointerdown', outside, true);
      document.addEventListener('keydown', escape);
      // Kept inside the window, where a page that does not scroll would cut it off.
      body.style.maxHeight = '';
      const room = window.innerHeight - body.getBoundingClientRect().top - 12;
      if (room >= 160 && room < body.offsetHeight) body.style.maxHeight = `${room}px`;
    } }, summary, body);
  return details;
}

/**
 * Text kept to one line and cut with an ellipsis, which opens in full when
 * selected. For the cells of a list, where a long sentence must not make its row tall.
 * @param {string} text
 */
export function oneLine(text) {
  const line = h('button', { class: 'one-line', type: 'button', 'aria-expanded': 'false',
    onclick: () => line.setAttribute('aria-expanded', String(line.getAttribute('aria-expanded') !== 'true')) }, text);
  return line;
}

/** Placeholder shown while a view waits for the server. */
export function loading(text) {
  return h('p', { class: 'state state--loading' }, text);
}

/**
 * A plain statement that something is missing or went wrong, with what to do next.
 * @param {string} title
 * @param {string} text
 * @param {...Node} actions  Buttons or links.
 */
export function notice(title, text, ...actions) {
  return h('div', { class: 'state' },
    h('h2', { class: 'state__title' }, title),
    h('p', null, text),
    actions.length > 0 && h('p', { class: 'state__actions' }, actions));
}

/** Say something through the page's live region, for people using a screen reader. */
function announce(text) {
  const region = document.getElementById('announcer');
  // Clearing first makes a repeated message ("Saved") get read again.
  region.textContent = '';
  requestAnimationFrame(() => { region.textContent = text; });
}

/**
 * A short confirmation next to a control ("Saved 12:41") that screen readers also hear.
 * @returns {{element: HTMLElement, show: (text: string, failed?: boolean) => void}}
 */
export function confirmation() {
  const element = h('span', { class: 'confirmation' });
  return {
    element,
    show(text, failed = false) {
      element.textContent = text;
      element.classList.toggle('confirmation--failed', failed);
      announce(text);
    },
  };
}

let tabSets = 0;

/**
 * A row of tabs with one pane each; only the selected pane is shown.
 *
 * @param {object} options
 * @param {string} options.id  Names this set of tabs: the selection is remembered under it
 *   (a display preference), and the ids of its elements start with it.
 * @param {Array<{key: string, label: string, tip?: string, keep?: boolean, hidden?: boolean,
 *   render: (pane: HTMLElement) => (void|(() => void))}>} options.items
 *   `render` fills the tab's empty pane each time the tab is selected and may return a function that
 *   tidies up when the tab is left. With `keep`, the pane is filled once, the first time the tab is
 *   selected, and stays as it is while other tabs show; it is tidied only by `destroy()`.
 *   A `hidden` tab is not offered until `show(key, true)`.
 * @param {string} [options.selected]  The tab to open with; otherwise the one remembered, else the first.
 * @param {(key: string) => void} [options.onSelect]  A tab was selected, by the user or by `select`.
 * @param {string} [options.label]  What the tabs are, for screen readers.
 * @returns {{element: HTMLElement, select: (key: string) => void, selected: () => string,
 *   pane: (key: string) => HTMLElement|null, show: (key: string, shown: boolean) => void, destroy: () => void}}
 */
export function tabs({ id, items, selected, onSelect, label }) {
  const set = `${id}-${++tabSets}`;
  const parts = items.map((item) => {
    const tab = h('button', { class: 'tabs__tab', type: 'button', role: 'tab', id: `${set}-tab-${item.key}`,
      'aria-controls': `${set}-pane-${item.key}`, 'aria-selected': 'false', tabindex: -1, hidden: item.hidden === true,
      dataset: { tab: item.key }, onclick: () => select(item.key) }, item.label);
    tip(tab, item.tip);
    const pane = h('div', { class: 'tabs__pane', role: 'tabpanel', id: `${set}-pane-${item.key}`,
      'aria-labelledby': tab.id, tabindex: 0, hidden: true, dataset: { pane: item.key } });
    return { item, tab, pane, tidy: null, filled: false };
  });
  const list = h('div', { class: 'tabs__list', role: 'tablist', 'aria-label': label,
    onkeydown: (event) => {
      const offered = parts.filter((part) => !part.tab.hidden);
      const at = offered.findIndex((part) => part.tab === document.activeElement);
      const to = { ArrowRight: at + 1, ArrowLeft: at - 1, Home: 0, End: offered.length - 1 }[event.key];
      if (at < 0 || to === undefined) return;
      event.preventDefault();
      const next = offered[(to + offered.length) % offered.length];
      select(next.item.key);
      next.tab.focus();
    } }, parts.map((part) => part.tab));
  const element = h('div', { class: 'tabs', dataset: { tabs: id } }, list, parts.map((part) => part.pane));
  let current = null;

  const find = (key) => parts.find((part) => part.item.key === key && !part.tab.hidden);

  function leave(part) {
    part.tab.setAttribute('aria-selected', 'false');
    part.tab.tabIndex = -1;
    part.pane.hidden = true;
    if (part.item.keep) return;
    part.tidy?.();
    part.tidy = null;
    part.pane.replaceChildren();
  }

  function select(key) {
    const part = find(key);
    if (!part || part === current) return;
    if (current) leave(current);
    current = part;
    part.tab.setAttribute('aria-selected', 'true');
    part.tab.tabIndex = 0;
    part.pane.hidden = false;
    if (!part.item.keep || !part.filled) {
      part.filled = true;
      part.tidy = part.item.render(part.pane) ?? null;
    }
    if (display.get().tabs?.[id] !== key) display.set({ tabs: { ...display.get().tabs, [id]: key } });
    if (opened) onSelect?.(key);
  }

  const first = () => parts.find((part) => !part.tab.hidden)?.item.key;
  // The tab the set opens with is not reported: nobody selected it.
  let opened = false;
  select(find(selected)?.item.key ?? find(display.get().tabs?.[id])?.item.key ?? first());
  opened = true;

  return {
    element,
    select,
    selected: () => current?.item.key ?? '',
    pane: (key) => parts.find((part) => part.item.key === key)?.pane ?? null,
    show(key, shown) {
      const part = parts.find((one) => one.item.key === key);
      if (!part) return;
      part.tab.hidden = !shown;
      // When the open tab is hidden, the first remaining one is selected.
      if (!shown && part === current) select(first());
    },
    destroy() {
      for (const part of parts) part.tidy?.();
    },
  };
}
