/**
 * Trends: the score and the chosen measures over the recordings in scope, one small
 * chart each.
 *
 * Each card reads out one recording at a time: its value with its status, and how
 * far it is from the patient's own first and previous recording of the same test
 * and hand. No card says whether a change is good or bad. Only the score rows (the
 * score, the clinician's own score, the total with penalties) have an agreed
 * direction, and their cards say which.
 *
 * The change from the first recording comes from the server. The change from the
 * previous one is computed here from two values the server sent, by the rule the
 * server uses for the first: only measured and estimated values are compared,
 * not a recording left out of comparisons, and for a movement measure only values
 * taken from the same point of the hand.
 */

import { cssColor, fitCanvas, onResize } from '../canvas.js';
import { h, notice, replace } from '../dom.js';
import { formatChange, formatDate, formatDateTime, lowerFirst, valueText } from '../format.js';
import { link } from '../router.js';
import { tip } from '../tip.js';
import { drawStatusPoint, valueNode } from '../trust.js';
import { chosenFor, choosable, measurePicker } from './measures.js';
import { testAndHand } from './rows.js';

/** @typedef {import('../types.js').CompareGroup} CompareGroup */
/** @typedef {import('../types.js').CompareRow} CompareRow */

const MISSING = { value: null, unit: '', status: 'unavailable', reasons: ['This recording has no such value.'] };
const FONT = '11px system-ui, sans-serif';
/** Room kept left and right of the first and the last point, in pixels. */
export const EDGE = 16;

function usable(value) {
  return value !== null && value.value !== null && (value.status === 'measured' || value.status === 'estimated');
}

function plotted(value) {
  return value !== null && value.value !== null && value.status !== 'unavailable';
}

/**
 * One measure over the recordings of a group.
 * @param {string} patient
 * @param {CompareGroup} group
 * @param {CompareRow} row
 * @param {object} [options]
 * @param {boolean} [options.primary]  The test's score: a larger card.
 * @param {boolean} [options.lit]  An answer or a report pointed at this measure.
 * @returns {{element: HTMLElement, destroy: () => void}}
 */
function trendCard(patient, group, row, { primary = false, lit = false } = {}) {
  const { recordings } = group;
  const count = recordings.length;
  const latest = count - 1;
  const leftOut = (i) => recordings[i].excluded;
  const comparable = (i) => usable(row.values[i]) && !leftOut(i) && (!row.points || row.points[i] === row.points[row.base]);

  /** The change of a recording's value from the nearest earlier one it can be compared with; null when there is none. */
  function fromPrevious(i) {
    if (row.base === null || i === row.base || !comparable(i)) return null;
    let before = i - 1;
    while (before >= 0 && !comparable(before)) before -= 1;
    // Right after the first usable value, the change from the previous one equals the change from the first.
    if (before < 0 || before === row.base) return null;
    const start = row.values[before].value;
    const difference = row.values[i].value - start;
    return { absolute: Math.round(difference * 1e4) / 1e4, percent: start ? Math.round(1000 * difference / Math.abs(start)) / 10 : null };
  }

  /** The lines under a value: its changes, or why a value with a number has none. */
  function changes(i) {
    const value = row.values[i];
    if (count < 2 || value === null || value.value === null) return [];
    if (row.base === null) return ['No usable value to compare.'];
    if (i === row.base) return ['Starting point'];
    if (leftOut(i)) return ['Left out of comparisons'];
    if (!row.change[i]) return [usable(value) && row.points && row.points[i] !== row.points[row.base] ? 'From another point of the hand' : 'Not compared'];
    const previous = fromPrevious(i);
    return [`Since first: ${formatChange(row.change[i], row.unit)}`, previous && `Since previous: ${formatChange(previous, row.unit)}`].filter(Boolean);
  }

  const when = h('div', { class: 'trend__when' });
  const figure = h('div', { class: 'trend__value' });
  const change = h('div', { class: 'trend__changes' });
  const canvas = tip(h('canvas', { class: 'trend__canvas', role: 'img', tabindex: 0,
    'aria-label': `${row.label} in time order: ` + recordings.map((recording, i) => `${formatDateTime(recording.started_at)}: ${valueText(row.values[i] ?? MISSING)}`).join('; ') }),
  count > 1 ? 'Point at a recording to read its value; the arrow keys do the same. Double-click or press Enter to open it.' : null);
  let active = latest;

  const xOf = (i, width) => (count === 1 ? width / 2 : EDGE + (i * (width - 2 * EDGE)) / (count - 1));

  function draw() {
    const { ctx, width, height } = fitCanvas(canvas);
    if (width === 0) return;
    const top = 10;
    const floor = height - 20;
    const numbers = row.values.filter(plotted).map((value) => value.value);
    const low = Math.min(0, ...numbers);
    const high = Math.max(0, ...numbers);
    // The scale starts at zero, so that a small change looks small.
    const yOf = (v) => (high === low ? (top + floor) / 2 : top + ((high - v) / (high - low)) * (floor - top));

    ctx.clearRect(0, 0, width, height);
    ctx.strokeStyle = cssColor('--line-strong');
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(0, Math.round(yOf(0)) + 0.5);
    ctx.lineTo(width, Math.round(yOf(0)) + 0.5);
    ctx.stroke();

    // The recording being read out.
    ctx.strokeStyle = cssColor('--line');
    ctx.beginPath();
    ctx.moveTo(Math.round(xOf(active, width)) + 0.5, top - 6);
    ctx.lineTo(Math.round(xOf(active, width)) + 0.5, floor + 4);
    ctx.stroke();

    // The line joins only values that are compared.
    ctx.strokeStyle = cssColor('--muted');
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    let joined = false;
    row.values.forEach((value, i) => {
      if (!usable(value) || leftOut(i)) return;
      if (joined) ctx.lineTo(xOf(i, width), yOf(value.value));
      else ctx.moveTo(xOf(i, width), yOf(value.value));
      joined = true;
    });
    ctx.stroke();

    row.values.forEach((value, i) => {
      const radius = i === active ? 5 : 3.5;
      if (plotted(value)) drawStatusPoint(ctx, xOf(i, width), yOf(value.value), value.status, { radius, color: cssColor('--series'), hollow: leftOut(i) });
      else drawStatusPoint(ctx, xOf(i, width), yOf(0), 'unavailable', { radius });
    });

    // The first and the last day under the ends of the line.
    ctx.font = FONT;
    ctx.fillStyle = cssColor('--muted');
    ctx.textBaseline = 'alphabetic';
    if (count > 1 && width >= 150) {
      ctx.textAlign = 'left';
      ctx.fillText(formatDate(recordings[0].started_at), 0, height - 3);
      ctx.textAlign = 'right';
      ctx.fillText(formatDate(recordings[latest].started_at), width, height - 3);
    }
  }

  function show(i) {
    active = i;
    when.textContent = formatDateTime(recordings[i].started_at) + (count > 1 && i === latest ? ' · latest' : '');
    replace(figure, valueNode(row.values[i] ?? MISSING));
    replace(change, changes(i).map((line) => h('div', null, line)));
    draw();
  }

  function nearest(event) {
    const box = canvas.getBoundingClientRect();
    const x = event.clientX - box.left;
    let best = 0;
    for (let i = 1; i < count; i++) if (Math.abs(xOf(i, box.width) - x) < Math.abs(xOf(best, box.width) - x)) best = i;
    return best;
  }

  const open = () => { location.hash = link.recording(patient, recordings[active].id); };
  canvas.addEventListener('pointermove', (event) => { if (nearest(event) !== active) show(nearest(event)); });
  canvas.addEventListener('pointerdown', (event) => show(nearest(event)));
  canvas.addEventListener('pointerleave', () => { if (active !== latest && document.activeElement !== canvas) show(latest); });
  canvas.addEventListener('blur', () => show(latest));
  canvas.addEventListener('dblclick', open);
  canvas.addEventListener('keydown', (event) => {
    const to = { ArrowLeft: active - 1, ArrowRight: active + 1, Home: 0, End: latest }[event.key];
    if (event.key === 'Enter') open();
    if (to === undefined || to < 0 || to > latest) return;
    event.preventDefault();
    show(to);
  });

  const title = tip(h('h3', { class: 'trend__title term', tabindex: row.definition ? 0 : null }, row.unit ? `${row.label} (${row.unit})` : row.label), row.definition);
  const element = h('article', { class: `trend${primary ? ' trend--score' : ''}${lit ? ' trend--lit' : ''}`, dataset: { measure: row.key } },
    title,
    row.better && h('p', { class: 'trend__direction' }, `A ${row.better} value is the better performance.`),
    h('div', { class: 'trend__readout' }, when, figure, change),
    // One recording is a value, not a trend: the chart comes with the second.
    count > 1 && canvas);
  show(latest);
  const stopWatching = count > 1 ? onResize(canvas, draw) : () => {};
  return { element, destroy: stopWatching };
}

/**
 * @param {object} options
 * @param {string} options.patient
 * @param {CompareGroup[]} options.groups
 * @param {string[]} options.notes  The server's remarks on the selection as a whole.
 * @param {Set<string>} options.lit  Measures an answer or a report pointed at: shown whatever is chosen, and marked.
 * @returns {{element: HTMLElement, destroy: () => void}}
 */
export function trendsTab({ patient, groups, notes, lit }) {
  const cards = new Set();
  const sections = groups.map((group) => {
    const named = groups.some((other) => other !== group && other.task === group.task && other.hand === group.hand);
    const grid = h('div', { class: 'trends__grid' });
    const [score] = group.rows;
    const mine = [];
    function fill(chosen) {
      for (const card of mine) {
        card.destroy();
        cards.delete(card);
      }
      mine.length = 0;
      mine.push(trendCard(patient, group, score, { primary: true, lit: lit.has(score.key) }),
        ...choosable(group).filter((row) => chosen.has(row.key) || lit.has(row.key)).map((row) => trendCard(patient, group, row, { lit: lit.has(row.key) })));
      replace(grid, mine.map((card) => card.element));
      for (const card of mine) cards.add(card);
    }
    fill(chosenFor('trends', group));
    return h('section', { class: 'trends__group' },
      h('div', { class: 'trends__head' },
        h('h2', null, testAndHand(group.task, group.hand) + (named && group.outcome_label ? `, ${lowerFirst(group.outcome_label)}` : '')),
        choosable(group).length > 0 && measurePicker({ tab: 'trends', group, onChange: fill })),
      group.recordings.length === 1 && h('p', { class: 'muted' }, 'One recording in scope: a trend takes two or more of the same test and hand.'),
      grid);
  });
  const element = h('div', { class: 'trends' },
    notes.map((text) => h('p', { class: 'banner' }, text)),
    groups.length === 0 && notice('Nothing to show', 'None of the recordings in scope has a recognized test.'),
    sections);
  return { element, destroy: () => { for (const card of cards) card.destroy(); } };
}
