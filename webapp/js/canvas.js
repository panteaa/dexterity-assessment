/**
 * Shared helpers for everything the app draws on a canvas: sharp pixels on
 * high-density screens, colors taken from the stylesheet, and fill patterns that
 * let areas be told apart without relying on color.
 */

const colors = new Map();

/** A color defined as a custom property in app.css, for example `cssColor('--ink')`. */
export function cssColor(name) {
  if (!colors.has(name)) colors.set(name, getComputedStyle(document.documentElement).getPropertyValue(name).trim());
  return colors.get(name);
}

/**
 * Match a canvas's pixels to its size on screen and return a context whose units
 * are CSS pixels.
 * @param {HTMLCanvasElement} canvas
 * @returns {{ctx: CanvasRenderingContext2D, width: number, height: number, ratio: number}}
 */
export function fitCanvas(canvas) {
  const ratio = window.devicePixelRatio || 1;
  const width = canvas.clientWidth;
  const height = canvas.clientHeight;
  const pixelWidth = Math.round(width * ratio);
  const pixelHeight = Math.round(height * ratio);
  // Assigning a canvas's size clears it, so only do it when the size really changed.
  if (canvas.width !== pixelWidth || canvas.height !== pixelHeight) {
    canvas.width = pixelWidth;
    canvas.height = pixelHeight;
  }
  const ctx = canvas.getContext('2d');
  ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
  return { ctx, width, height, ratio };
}

/**
 * A canvas of a fixed size on screen, for small drawings such as legend samples
 * and the charts inside table rows.
 * @returns {{canvas: HTMLCanvasElement, ctx: CanvasRenderingContext2D}}
 */
export function fixedCanvas(width, height) {
  const ratio = window.devicePixelRatio || 1;
  const canvas = document.createElement('canvas');
  canvas.width = Math.round(width * ratio);
  canvas.height = Math.round(height * ratio);
  canvas.style.width = `${width}px`;
  canvas.style.height = `${height}px`;
  const ctx = canvas.getContext('2d');
  ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
  return { canvas, ctx };
}

/**
 * Call `redraw` whenever the element changes size.
 * @returns {() => void} Call to stop watching.
 */
export function onResize(element, redraw) {
  const observer = new ResizeObserver(() => redraw());
  observer.observe(element);
  return () => observer.disconnect();
}

/**
 * How much a wheel event zooms a picture, or null when it is plain scrolling, which
 * is left to the page. Zooming takes Ctrl or Cmd with the wheel. A pinch on a
 * trackpad arrives the same way, as wheel events with `ctrlKey` set, in far smaller
 * steps than a wheel's, so it counts for more; no single event zooms by more than
 * about a third.
 * @param {WheelEvent} event
 * @returns {number|null}  Factor to multiply the magnification by.
 */
export function wheelZoom(event) {
  if (!event.ctrlKey && !event.metaKey) return null;
  // The browser would otherwise zoom the whole page.
  event.preventDefault();
  const change = -event.deltaY * (event.ctrlKey ? 0.01 : 0.0015);
  return Math.exp(Math.max(-0.3, Math.min(0.3, change)));
}

/** The rule above in the words shown next to a picture that can be zoomed. */
export const WHEEL_ZOOM_HINT = 'Ctrl or Cmd + scroll to zoom';

/**
 * A fill made of lines or dots in one color on a transparent ground.
 * @param {CanvasRenderingContext2D} ctx
 * @param {'diagonal'|'cross'|'dots'} kind
 * @param {string} color
 * @returns {CanvasPattern}
 */
export function hatch(ctx, kind, color) {
  const size = 6;
  const ratio = window.devicePixelRatio || 1;
  const tile = document.createElement('canvas');
  tile.width = tile.height = size * ratio;
  const t = tile.getContext('2d');
  t.scale(ratio, ratio);
  t.strokeStyle = t.fillStyle = color;
  t.lineWidth = 1.2;
  if (kind === 'dots') {
    t.beginPath();
    t.arc(size / 2, size / 2, 1.1, 0, 2 * Math.PI);
    t.fill();
  } else {
    // Each stroke is repeated one tile away so the lines join up across tile edges.
    t.beginPath();
    for (const shift of [-size, 0, size]) {
      t.moveTo(shift, size);
      t.lineTo(shift + size, 0);
      if (kind === 'cross') {
        t.moveTo(shift, 0);
        t.lineTo(shift + size, size);
      }
    }
    t.stroke();
  }
  const pattern = ctx.createPattern(tile, 'repeat');
  // The tile holds device pixels; shrink it back so the pattern has the same
  // spacing on every screen.
  pattern.setTransform(new DOMMatrix().scale(1 / ratio));
  return pattern;
}

function roundUp(value, steps) {
  if (value <= 0) return 1;
  const magnitude = 10 ** Math.floor(Math.log10(value));
  const step = steps.find((candidate) => candidate * magnitude >= value);
  // Rounded to clear the tiny error of multiplying by a power of ten below one.
  return Number((step * magnitude).toPrecision(2));
}

/** Round a value up to a number that reads well as the top of an axis, such as 1.5 or 40. */
export function niceCeiling(value) {
  return roundUp(value, [1, 1.2, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10]);
}

/** Round a value up to a spacing that reads well between the lines of an axis: 1, 2, 2.5 or 5 times a power of ten. */
export function niceStep(value) {
  return roundUp(value, [1, 2, 2.5, 5, 10]);
}
