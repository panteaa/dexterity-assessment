/**
 * One way of showing how far something can be trusted, used everywhere.
 *
 *   measured     plain
 *   estimated    "≈" and a dotted underline
 *   unreliable   grayed, an exclamation mark, the word, and the first reason on one line
 *   unavailable  a dash, the words, and the first reason on one line
 *
 * Resting the pointer on a value that is not simply measured, or reaching it with
 * the keyboard, shows what its status means and its first reasons; selecting it
 * opens all of them.
 *
 * Chart points are drawn in the same four steps by `drawStatusPoint`. The timeline
 * and the hand drawn on the videos follow the same order (plain, marked, grayed,
 * absent) with shapes of their own, each explained in a key next to it. No step is
 * told apart by color alone.
 */

import { cssColor } from './canvas.js';
import { h } from './dom.js';
import { formatNumber, unitFor } from './format.js';
import { tip, tipLines } from './tip.js';

/** @typedef {import('./types.js').Value} Value */
/** @typedef {import('./types.js').Status} Status */

const WORDS = { measured: 'measured', estimated: 'estimated', unreliable: 'unreliable', unavailable: 'not available' };
/** What each status says about a value, for its hover help. */
const MEANINGS = {
  measured: 'Measured: seen directly in the recording.',
  estimated: 'Estimated: worked out with an assumption.',
  unreliable: 'Unreliable: computed on weak evidence.',
  unavailable: 'Not available: could not be worked out.',
};
/** How many reasons a tip gives before it points to the full list. */
const TIP_REASONS = 2;
const MARKS = { estimated: '≈', unreliable: '!', unavailable: '—' };

/** A status this app does not know is shown as unreliable rather than passed off as fine. */
function known(status) {
  return status in WORDS ? status : 'unreliable';
}

/** The rank of a status, from the most trusted (0) to the least. */
function rank(status) {
  return Object.keys(WORDS).indexOf(known(status));
}

/**
 * Whether one status is worse than another.
 * @param {Status} status
 * @param {Status} than
 */
export function isWorse(status, than) {
  return rank(status) > rank(than);
}

/**
 * The least trusted of several statuses.
 * @param {Status[]} statuses  At least one.
 * @returns {Status}
 */
export function worstOf(statuses) {
  return statuses.reduce((worst, status) => (isWorse(status, worst) ? status : worst));
}

function mark(status) {
  return MARKS[status] ? h('span', { class: `trust-mark trust-mark--${status}`, 'aria-hidden': 'true' }, MARKS[status]) : null;
}

/**
 * The hover help of a status: what it means, and the first reasons given for it.
 * @param {Status} status
 * @param {string[]} [reasons]
 * @param {boolean} [opens]  The full list opens when the value is selected.
 */
export function statusTip(status, reasons = [], opens = false) {
  const more = reasons.length - TIP_REASONS;
  return tipLines(MEANINGS[known(status)], reasons.slice(0, opens ? TIP_REASONS : reasons.length),
    opens && more > 0 && `Select the value to read ${more === 1 ? 'one more reason' : `${more} more reasons`}.`);
}

/**
 * A number with its unit and its status.
 *
 * @param {Value} value
 * @param {object} [options]
 * @param {boolean} [options.reasonsShown]  Print every reason under the value, for the one
 *   place where they are read. Elsewhere a value must not make its row or tile tall: it
 *   opens its reasons when selected, and an unreliable or unavailable value shows the
 *   first of them on one line.
 * @param {boolean} [options.compact]  For a cell of a dense table: the mark and the number only. The status
 *   word and every reason are in the hover help, which the keyboard reaches too.
 * @returns {HTMLElement}  A block element; put it in a cell, list item or div.
 */
export function valueNode(value, { reasonsShown = false, compact = false } = {}) {
  const status = value.value === null ? 'unavailable' : known(value.status);
  // A percent sign is attached to its number; every other unit follows a space.
  const percent = value.unit === '%';
  const figure = h('span', { class: 'value__figure' },
    mark(status),
    status !== 'unavailable' && [
      h('span', { class: 'value__number' }, formatNumber(value.value), percent && '%'),
      value.unit && !percent && h('span', { class: 'value__unit' }, unitFor(value.value, value.unit)),
    ],
    h('span', { class: 'value__status' }, WORDS[status]));
  const reasons = status === 'measured' ? [] : value.reasons;
  if (compact) {
    const node = h('div', { class: `value value--compact value--${status}` }, figure);
    if (status !== 'measured') {
      figure.tabIndex = 0;
      tip(figure, statusTip(status, reasons));
    }
    return node;
  }
  const list = reasons.length > 0 && h('ul', { class: 'value__reasons' }, reasons.map((sentence) => h('li', null, sentence)));

  if (!list || reasonsShown) {
    if (status !== 'measured' && !list) tip(figure, statusTip(status));
    return h('div', { class: `value value--${status}` }, figure, list);
  }
  return h('div', { class: `value value--${status}` },
    h('details', { class: 'value__why' },
      tip(h('summary', null, figure,
        // The list repeats this line in full, so a screen reader gets the list only.
        status !== 'estimated' && h('span', { class: 'value__first', 'aria-hidden': 'true' }, reasons[0])),
      statusTip(status, reasons, true)),
      list));
}

/**
 * A status on its own, for a whole recording or a check in the quality panel.
 * @param {Status} status
 * @param {string[]} [reasons]  Shown in the hover help, after what the status means.
 */
export function statusNode(status, reasons = []) {
  const shown = known(status);
  return tip(h('span', { class: `status status--${shown}` }, mark(shown), WORDS[shown]), statusTip(shown, reasons));
}

/** The word for a status, as it reads in a sentence: "not available" for `unavailable`. */
export function statusWord(status) {
  return WORDS[known(status)];
}

/** The legend at the bottom of every page that names the marks; what each means is in its hover help. */
export function trustLegend() {
  const entry = (status) => statusNode(status);
  return [
    tip(h('span', { class: 'term', tabindex: 0 }, 'How results are marked:'),
      'Every result says how far it can be trusted. Rest the pointer on a value, or select it, to read why.'),
    entry('measured'), entry('estimated'), entry('unreliable'), entry('unavailable'),
  ];
}

/**
 * Draw one point according to its status.
 *
 * measured: a solid disc. estimated: the disc with a dashed ring around it.
 * unreliable: gray, crossed out. unavailable: a short dash and no point.
 *
 * @param {CanvasRenderingContext2D} ctx
 * @param {number} x
 * @param {number} y
 * @param {Status} status
 * @param {object} [options]
 * @param {number} [options.radius]
 * @param {string} [options.color]   Color of a measured or estimated point.
 * @param {boolean} [options.hollow] Draw the disc as a ring (a recording left out of comparisons).
 */
export function drawStatusPoint(ctx, x, y, status, { radius = 5, color = cssColor('--ink'), hollow = false } = {}) {
  const shown = known(status);
  const gray = cssColor('--grayed');
  ctx.save();
  ctx.lineWidth = 1.5;
  if (shown === 'unavailable') {
    ctx.strokeStyle = gray;
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(x - radius, y);
    ctx.lineTo(x + radius, y);
    ctx.stroke();
    ctx.restore();
    return;
  }
  const ink = shown === 'unreliable' ? gray : color;
  ctx.fillStyle = hollow ? cssColor('--surface') : ink;
  ctx.strokeStyle = ink;
  ctx.beginPath();
  ctx.arc(x, y, radius, 0, 2 * Math.PI);
  ctx.fill();
  ctx.stroke();
  if (shown === 'estimated') {
    ctx.setLineDash([2.5, 2.5]);
    ctx.beginPath();
    ctx.arc(x, y, radius + 3.5, 0, 2 * Math.PI);
    ctx.stroke();
  }
  if (shown === 'unreliable') {
    const reach = radius + 3;
    ctx.beginPath();
    ctx.moveTo(x - reach, y - reach);
    ctx.lineTo(x + reach, y + reach);
    ctx.moveTo(x - reach, y + reach);
    ctx.lineTo(x + reach, y - reach);
    ctx.stroke();
  }
  ctx.restore();
}
