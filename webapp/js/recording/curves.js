/**
 * Drawing a quantity against time: the curves of the timeline and the small curves
 * in the range-of-motion table.
 *
 * A curve is drawn according to its status: plain when measured, dashed when estimated,
 * gray when unreliable. Where the quantity is not available the line stops and
 * starts again; nothing is drawn across a gap.
 */

import { cssColor, fixedCanvas, niceStep } from '../canvas.js';
import { formatNumber } from '../format.js';

/** @typedef {import('./model.js').Curve} Curve */

/** The colors of the first and the second curve on the timeline. */
export const CURVE_COLORS = ['--series', '--event-b'];

/** Share of the samples left outside the axis at each end, so that a lone spike does not flatten the rest. */
const OUTSIDE = 0.002;

/**
 * The axis for a curve. It is the same for the whole recording, however far the
 * timeline is zoomed in; it starts at zero when the quantity is never negative and
 * uses round steps.
 * @param {Curve} curve
 * @returns {{lo: number, hi: number, step: number, empty: boolean}}
 */
export function axisOf(curve) {
  const finite = Float32Array.from(curve.values.filter((value) => !Number.isNaN(value))).sort();
  if (finite.length === 0) return { lo: 0, hi: 1, step: 0.5, empty: true };
  const cut = finite.length > 500 ? Math.floor(finite.length * OUTSIDE) : 0;
  let lo = finite[cut];
  let hi = finite[finite.length - 1 - cut];
  if (lo >= 0) lo = 0;
  if (hi <= lo) hi = lo + 1;
  const step = niceStep((hi - lo) / 3);
  // Rounded to clear the error of dividing by a step below one.
  const whole = (value, round) => Number((round(value / step) * step).toPrecision(10));
  return { lo: whole(lo, Math.floor), hi: whole(hi, Math.ceil), step, empty: false };
}

/** The values an axis is labeled at, from its lowest to its highest. */
export function ticksOf(axis) {
  const ticks = [];
  for (let i = 0; axis.lo + i * axis.step <= axis.hi + axis.step * 1e-6; i++) ticks.push(Number((axis.lo + i * axis.step).toPrecision(10)));
  return ticks;
}

/** The value of a curve at a moment: that of the nearest sample, NaN outside the sampled time. */
export function valueAt(curve, t) {
  const sample = Math.round((t - curve.t0) / curve.dt);
  return sample >= 0 && sample < curve.values.length ? curve.values[sample] : NaN;
}

/** A value of a curve as text, rounded to three significant digits. */
export function curveNumber(value) {
  return formatNumber(Number(value.toPrecision(3)));
}

/**
 * Stroke a curve.
 * @param {CanvasRenderingContext2D} ctx
 * @param {Curve} curve
 * @param {object} frame
 * @param {(t: number) => number} frame.xOf
 * @param {(value: number) => number} frame.yOf
 * @param {number} frame.from  First moment to draw, seconds.
 * @param {number} frame.to    Last moment to draw.
 * @param {string} frame.color A custom property of the stylesheet, such as `--series`.
 * @param {number} [frame.weight]
 */
export function strokeCurve(ctx, curve, { xOf, yOf, from, to, color, weight = 1.4 }) {
  const first = Math.max(0, Math.floor((from - curve.t0) / curve.dt) - 1);
  const last = Math.min(curve.values.length - 1, Math.ceil((to - curve.t0) / curve.dt) + 1);
  ctx.save();
  ctx.strokeStyle = cssColor(curve.status === 'unreliable' ? '--grayed' : color);
  ctx.lineWidth = weight;
  ctx.lineJoin = 'round';
  if (curve.status === 'estimated') ctx.setLineDash([5, 3]);
  ctx.beginPath();
  let drawing = false;
  let alone = null;
  for (let i = first; i <= last; i++) {
    const value = curve.values[i];
    if (Number.isNaN(value)) {
      // A sample with a gap on both sides would otherwise leave no trace.
      if (alone) ctx.rect(alone[0] - 0.5, alone[1] - 0.5, 1, 1);
      drawing = false;
      alone = null;
      continue;
    }
    const [x, y] = [xOf(curve.t0 + i * curve.dt), yOf(value)];
    if (drawing) {
      ctx.lineTo(x, y);
      alone = null;
    } else {
      ctx.moveTo(x, y);
      alone = [x, y];
    }
    drawing = true;
  }
  ctx.stroke();
  ctx.restore();
}

/**
 * A small picture of a curve over the whole recording, with no axis: its shape only.
 * @param {Curve} curve
 * @param {number} width
 * @param {number} height
 * @returns {HTMLCanvasElement}
 */
export function sparkline(curve, width = 120, height = 26) {
  const { canvas, ctx } = fixedCanvas(width, height);
  const axis = axisOf(curve);
  const duration = curve.dt * Math.max(1, curve.values.length - 1);
  canvas.className = 'sparkline';
  canvas.setAttribute('role', 'img');
  canvas.setAttribute('aria-label', `${curve.label} over the recording`);
  if (axis.empty) return canvas;
  strokeCurve(ctx, curve, {
    xOf: (t) => 1 + ((t - curve.t0) / duration) * (width - 2),
    yOf: (value) => height - 2 - ((value - axis.lo) / (axis.hi - axis.lo)) * (height - 4),
    from: curve.t0, to: curve.t0 + duration, color: '--series', weight: 1,
  });
  return canvas;
}
