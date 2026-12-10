/**
 * Drawing a tracked hand.
 *
 * The same drawing is used on the two videos and in the 3D view, so a point looks
 * the same wherever it appears. How each of the 21 points was obtained decides its
 * shape:
 *
 *   seen by both cameras   solid dot, solid bones
 *   seen by one camera     ring
 *   interpolated           small square outline (bridged across a short gap)
 *   uncertain              gray cross (estimated error above the result's threshold)
 *   missing                nothing is drawn
 *
 * Color only says which finger a point belongs to.
 */

import { cssColor } from './canvas.js';

/** Bones as pairs of point numbers; the layout is the one in ue_assess/pose/hand_models.py. */
const BONES = [
  [0, 1], [1, 2], [2, 3], [3, 4],
  [0, 5], [5, 6], [6, 7], [7, 8],
  [0, 9], [9, 10], [10, 11], [11, 12],
  [0, 13], [13, 14], [14, 15], [15, 16],
  [0, 17], [17, 18], [18, 19], [19, 20],
];

export const WRIST = 0;
/** The knuckle at the base of the middle finger. The direction from the wrist to it is the way the hand points. */
export const MIDDLE_KNUCKLE = 9;
export const POINTS = 21;

/** Fingers in point order: points 1-4 are the thumb, 5-8 the index finger, and so on. */
export const FINGERS = [
  { name: 'Thumb', color: '--finger-thumb' },
  { name: 'Index', color: '--finger-index' },
  { name: 'Middle', color: '--finger-middle' },
  { name: 'Ring', color: '--finger-ring' },
  { name: 'Little', color: '--finger-little' },
];

// How a point was obtained, as stored in skeleton_quality.u8 (ue_assess/pose/fuse.py).
const MISSING = 0;
const ONE_VIEW = 2;
const INTERPOLATED = 3;

/** The four ways a point can be drawn, from most to least certain. */
export const POINT_STYLES = [
  { key: 'both', label: 'Both cameras' },
  { key: 'one', label: 'One camera' },
  { key: 'interpolated', label: 'Filled in across a short gap' },
  { key: 'uncertain', label: 'Uncertain' },
];
const RANK = { both: 0, one: 1, interpolated: 2, uncertain: 3 };

/**
 * How to draw a point, from how it was obtained and its estimated error.
 * @param {number} state        How the point was obtained: 0 missing, 1 both cameras, 2 one camera, 3 interpolated.
 * @param {number} errorMm      Estimated position error; 255 means unknown or larger.
 * @param {number} uncertainMm  Above this error a point counts as uncertain.
 * @returns {'both'|'one'|'interpolated'|'uncertain'|null}  Null when there is nothing to draw.
 */
export function pointStyle(state, errorMm, uncertainMm) {
  if (state === MISSING) return null;
  if (errorMm > uncertainMm) return 'uncertain';
  if (state === ONE_VIEW) return 'one';
  if (state === INTERPOLATED) return 'interpolated';
  return 'both';
}

function colorOf(point, muted) {
  if (muted) return cssColor('--hand-other');
  return point === WRIST ? cssColor('--hand-wrist') : cssColor(FINGERS[Math.floor((point - 1) / 4)].color);
}

/**
 * Draw one point in the given style. Exported so that legends show exactly what
 * the overlays draw.
 */
export function drawPoint(ctx, x, y, style, color, radius) {
  const outline = cssColor('--hand-outline');
  ctx.save();
  ctx.lineJoin = 'round';
  if (style === 'uncertain') {
    const reach = radius * 1.1;
    for (const [stroke, width] of [[outline, radius * 0.95], [cssColor('--hand-uncertain'), radius * 0.5]]) {
      ctx.strokeStyle = stroke;
      ctx.lineWidth = width;
      ctx.beginPath();
      ctx.moveTo(x - reach, y - reach);
      ctx.lineTo(x + reach, y + reach);
      ctx.moveTo(x - reach, y + reach);
      ctx.lineTo(x + reach, y - reach);
      ctx.stroke();
    }
  } else {
    ctx.beginPath();
    if (style === 'interpolated') ctx.rect(x - radius, y - radius, 2 * radius, 2 * radius);
    else ctx.arc(x, y, radius, 0, 2 * Math.PI);
    if (style === 'both') {
      ctx.fillStyle = color;
      ctx.fill();
      ctx.strokeStyle = outline;
      ctx.lineWidth = radius * 0.3;
      ctx.stroke();
    } else {
      // A dark line under the colored one keeps a ring visible on any background.
      ctx.strokeStyle = outline;
      ctx.lineWidth = radius * 0.95;
      ctx.stroke();
      ctx.strokeStyle = color;
      ctx.lineWidth = radius * 0.5;
      ctx.stroke();
    }
  }
  ctx.restore();
}

/**
 * Draw a hand.
 *
 * @param {CanvasRenderingContext2D} ctx
 * @param {(point: number) => ([number, number]|null)} position  Where a point is on the
 *   canvas, or null when it has no position.
 * @param {(point: number) => ('both'|'one'|'interpolated'|'uncertain'|null)} style
 * @param {object} options
 * @param {number} options.size    Radius of a point in the context's units.
 * @param {boolean} options.muted  Draw in one quiet color: a hand that is not the tested one.
 */
export function drawHand(ctx, position, style, { size, muted }) {
  const places = [];
  const styles = [];
  for (let point = 0; point < POINTS; point++) {
    const drawn = style(point);
    const place = drawn ? position(point) : null;
    places.push(place);
    styles.push(place ? drawn : null);
  }

  ctx.save();
  ctx.lineCap = 'round';
  for (const [from, to] of BONES) {
    if (!styles[from] || !styles[to]) continue;
    // A bone is only as certain as the weaker of its two ends.
    const weaker = RANK[styles[from]] >= RANK[styles[to]] ? styles[from] : styles[to];
    const color = weaker === 'uncertain' ? cssColor('--hand-uncertain') : colorOf(to, muted);
    ctx.setLineDash(weaker === 'both' ? [] : [size * 1.2, size * 1.2]);
    for (const [stroke, width] of [[cssColor('--hand-outline'), size * 0.95], [color, size * 0.5]]) {
      ctx.strokeStyle = stroke;
      ctx.lineWidth = width;
      ctx.beginPath();
      ctx.moveTo(places[from][0], places[from][1]);
      ctx.lineTo(places[to][0], places[to][1]);
      ctx.stroke();
    }
  }
  ctx.restore();

  for (let point = 0; point < POINTS; point++) {
    if (styles[point]) drawPoint(ctx, places[point][0], places[point][1], styles[point], colorOf(point, muted), size);
  }
}
