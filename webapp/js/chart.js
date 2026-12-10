/**
 * Two charts: the small chart at the end of each row of a comparison (`rowChart`),
 * and a test score over time (`progressChart`). No view uses `progressChart` now;
 * the Trends tab draws its own charts (patient/trends.js).
 *
 * Both start their scale at zero, so that a small change looks small, and both draw
 * every point according to its status (see trust.js). Neither says whether a change
 * is good or bad.
 */

import { cssColor, fitCanvas, fixedCanvas, niceStep, onResize } from './canvas.js';
import { h } from './dom.js';
import { dayKey, formatClock, formatDate, formatNumber, valueText } from './format.js';
import { drawStatusPoint } from './trust.js';

/** @typedef {import('./types.js').Value} Value */

const FONT = '12px system-ui, sans-serif';

/** Values that can be placed on a scale and joined by a line. */
function usable(value) {
  return value !== null && value.value !== null && (value.status === 'measured' || value.status === 'estimated');
}

function plotted(value) {
  return value !== null && value.value !== null && value.status !== 'unavailable';
}

/**
 * A test score against date, one point per recording.
 *
 * Recordings are spaced evenly in the order they were made, with the date written
 * under each day's first recording; several attempts on one day would otherwise
 * fall on top of one another.
 *
 * @param {Array<{id: string, when: string|null, value: Value, excluded: boolean}>} points  Oldest first.
 * @param {object} options
 * @param {string} options.label   What the score is called.
 * @param {string} options.unit
 * @param {(id: string) => void} options.onOpen  Called when a point is selected.
 * @returns {{element: HTMLElement, destroy: () => void}}
 */
export function progressChart(points, { label, unit, onOpen }) {
  const canvas = h('canvas', {
    class: 'chart__canvas',
    role: 'img',
    'aria-label': `${label} over time. ` + points.map((p) => `${formatDate(p.when)} ${formatClock(p.when)}: ${valueText(p.value)}`
      + (p.excluded ? ' (left out of comparisons)' : '')).join('; '),
  });
  const element = h('figure', { class: 'chart' },
    h('figcaption', { class: 'chart__caption' }, unit ? `${label} (${unit})` : label), canvas);
  /** @type {Array<{x: number, y: number, id: string}>} */
  let targets = [];

  function draw() {
    const { ctx, width, height } = fitCanvas(canvas);
    const left = 48, right = 16, top = 26, bottom = 44;
    const floor = height - bottom;
    const slot = (width - left - right) / points.length;
    // About four lines at round values, with a little air above the highest point.
    const highest = Math.max(0, ...points.filter((p) => plotted(p.value)).map((p) => p.value.value)) * 1.05;
    const step = niceStep(highest / 4);
    const lines = Math.max(1, Math.ceil(highest / step));
    const peak = step * lines;
    const xOf = (i) => left + (i + 0.5) * slot;
    const yOf = (v) => floor - (v / peak) * (floor - top);

    ctx.clearRect(0, 0, width, height);
    ctx.font = FONT;
    ctx.textBaseline = 'middle';

    // Horizontal guides with the scale written at the left.
    ctx.textAlign = 'right';
    for (let line = 0; line <= lines; line++) {
      const v = step * line;
      ctx.strokeStyle = cssColor(line === 0 ? '--line-strong' : '--line');
      ctx.beginPath();
      ctx.moveTo(left, Math.round(yOf(v)) + 0.5);
      ctx.lineTo(width - right, Math.round(yOf(v)) + 0.5);
      ctx.stroke();
      ctx.fillStyle = cssColor('--muted');
      ctx.fillText(formatNumber(v), left - 8, yOf(v));
    }

    // Dates along the bottom: the date once per day, the time under every point.
    ctx.textAlign = 'center';
    let lastDateEnd = -Infinity;
    points.forEach((p, i) => {
      ctx.fillStyle = cssColor('--muted');
      if (slot >= 44) ctx.fillText(formatClock(p.when), xOf(i), floor + 14);
      if (i === 0 || dayKey(p.when) !== dayKey(points[i - 1].when)) {
        const text = formatDate(p.when);
        const half = ctx.measureText(text).width / 2;
        if (xOf(i) - half > lastDateEnd + 8) {
          ctx.fillStyle = cssColor('--ink');
          ctx.fillText(text, Math.max(left + half, xOf(i)), floor + 32);
          lastDateEnd = Math.max(left + half, xOf(i)) + half;
        }
      }
    });

    // The line joins only recordings that can be compared.
    ctx.strokeStyle = cssColor('--muted');
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    let joined = false;
    points.forEach((p, i) => {
      if (!usable(p.value) || p.excluded) return;
      if (joined) ctx.lineTo(xOf(i), yOf(p.value.value));
      else ctx.moveTo(xOf(i), yOf(p.value.value));
      joined = true;
    });
    ctx.stroke();

    targets = [];
    points.forEach((p, i) => {
      const drawn = plotted(p.value);
      // A recording without a score keeps its place in time, as a dash on the baseline.
      const y = drawn ? yOf(p.value.value) : floor - 8;
      drawStatusPoint(ctx, xOf(i), y, drawn ? p.value.status : 'unavailable', { color: cssColor('--series'), hollow: p.excluded });
      targets.push({ x: xOf(i), y, id: p.id });
      if (slot >= 44 && drawn) {
        ctx.fillStyle = cssColor(p.value.status === 'unreliable' ? '--grayed' : '--ink');
        ctx.fillText(valueText({ ...p.value, unit: '' }), xOf(i), y - 16);
      }
    });
  }

  function targetAt(event) {
    const box = canvas.getBoundingClientRect();
    const x = event.clientX - box.left;
    const y = event.clientY - box.top;
    return targets.find((t) => Math.hypot(t.x - x, t.y - y) <= 12);
  }

  canvas.addEventListener('pointermove', (event) => {
    canvas.style.cursor = targetAt(event) ? 'pointer' : 'default';
  });
  canvas.addEventListener('click', (event) => {
    const target = targetAt(event);
    if (target) onOpen(target.id);
  });
  const stopWatching = onResize(canvas, draw);
  return { element, destroy: stopWatching };
}

/**
 * The values of one comparison row as a small chart, one point per recording.
 * @param {(Value|null)[]} values  In time order; null where a recording has no such value.
 * @returns {HTMLCanvasElement}
 */
export function rowChart(values) {
  const width = 40 + 26 * values.length;
  const height = 44;
  const { canvas, ctx } = fixedCanvas(width, height);
  canvas.className = 'row-chart';
  canvas.setAttribute('role', 'img');
  canvas.setAttribute('aria-label', 'Values in time order: ' + values.map((v) => (v ? valueText(v) : '—')).join(', '));

  const numbers = values.filter(plotted).map((v) => v.value);
  const low = Math.min(0, ...numbers);
  const high = Math.max(0, ...numbers);
  const pad = 9;
  const xOf = (i) => 20 + 26 * i + 13;
  const yOf = (v) => (high === low ? height / 2 : pad + ((high - v) / (high - low)) * (height - 2 * pad));

  // The zero line, so the size of a change can be judged against the size of the value.
  ctx.strokeStyle = cssColor('--line-strong');
  ctx.beginPath();
  ctx.moveTo(8, Math.round(yOf(0)) + 0.5);
  ctx.lineTo(width - 8, Math.round(yOf(0)) + 0.5);
  ctx.stroke();

  ctx.strokeStyle = cssColor('--muted');
  ctx.lineWidth = 1.5;
  ctx.beginPath();
  let joined = false;
  values.forEach((v, i) => {
    if (!usable(v)) return;
    if (joined) ctx.lineTo(xOf(i), yOf(v.value));
    else ctx.moveTo(xOf(i), yOf(v.value));
    joined = true;
  });
  ctx.stroke();

  values.forEach((v, i) => {
    if (plotted(v)) drawStatusPoint(ctx, xOf(i), yOf(v.value), v.status, { radius: 3.5, color: cssColor('--series') });
    else drawStatusPoint(ctx, xOf(i), yOf(0), 'unavailable', { radius: 3.5 });
  });
  return canvas;
}
