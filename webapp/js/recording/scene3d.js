/**
 * The 3D view: the tested hand over the table, seen from any side.
 *
 * Positions are meters in the table frame the analysis works in (x and y along the
 * table, z up from it), whose directions follow the reference camera and say nothing
 * about where the patient sits. The named views therefore take the patient's side
 * from the recording itself (`patientSide`). The view turns around one fixed point and
 * keeps one scale for the whole recording: it is never re-centered or resized to
 * follow the hand, so a small hand looks small and a movement across the table looks
 * like one.
 *
 * Nothing is drawn in perspective. Lines that are parallel on the table stay
 * parallel on screen, which keeps the scale bar true everywhere in the picture.
 */

import { WHEEL_ZOOM_HINT, cssColor, fitCanvas, onResize, wheelZoom } from '../canvas.js';
import { h } from '../dom.js';
import { tip } from '../tip.js';
import { lowerFirst, siteNumber } from '../format.js';
import { MIDDLE_KNUCKLE, WRIST, drawHand } from '../hand.js';
import { positionAt, sampleAt, styleAt } from './model.js';

/** @typedef {import('./model.js').RecordingModel} RecordingModel */

/** How much of the wrist's past path is shown, in seconds. */
const TRAIL_S = 1;
/** Spacing of the lines on the table, in meters. */
const GRID_M = 0.1;
/** Part of the view's smaller side that the working area fills at the starting zoom. */
const FILL = 0.42;
/** Height of the strips along the top and the bottom of the view that hold its buttons and its scale bar. */
const STRIP_PX = 36;
/** The narrowest view, in pixels, in which the cameras are drawn with their names. */
const NAMES_PX = 340;
/**
 * How consistently the tested hand must point in one direction for that direction
 * to show where the patient sits: the length of the mean of its pointing directions,
 * from 0 (all directions equally) to 1 (always the same one). A hand at work on a
 * test points much the same way throughout, which gives a value close to 1.
 */
const STEADY_POINTING = 0.5;
/** The minimum number of hand-direction samples that can show where the patient sits: half a second at 60 a second. */
const POINTING_SAMPLES = 30;
/**
 * How high the eye is in the view from the patient's side: 45 degrees up from the
 * middle of the working area, about where a seated patient's eyes are, roughly as
 * high above the table as they are back from the apparatus.
 */
const PATIENT_EYE = Math.PI / 4;

/** The points the equipment is drawn from: `sites` as dots, every other entry as an outline. */
function apparatusParts(model) {
  const display = model.result.task?.apparatus?.display ?? {};
  const outlines = Object.entries(display)
    .filter(([name, points]) => name !== 'sites' && name !== 'pixels' && Array.isArray(points))
    .map(([, points]) => points);
  return { sites: display.sites ?? [], outlines };
}

/**
 * The part of the table the view is built around: the equipment and where the
 * wrist went. Taken once for the whole recording.
 * @param {RecordingModel} model
 * @returns {{center: [number, number, number], radius: number}}
 */
function workingArea(model) {
  const { sites, outlines } = apparatusParts(model);
  const xs = [];
  const ys = [];
  for (const point of [...sites, ...outlines.flat()]) {
    xs.push(point[0]);
    ys.push(point[1]);
  }
  if (model.skeleton && model.tested !== null) {
    const wristX = [];
    const wristY = [];
    for (let sample = 0; sample < model.skeleton.samples; sample++) {
      const wrist = positionAt(model, sample, model.tested, WRIST);
      if (wrist) {
        wristX.push(wrist[0]);
        wristY.push(wrist[1]);
      }
    }
    // The outermost two percent on each side are left out: a few badly placed
    // points must not decide the scale of the whole view.
    for (const [values, into] of [[wristX, xs], [wristY, ys]]) {
      values.sort((a, b) => a - b);
      if (values.length) into.push(values[Math.floor(values.length * 0.02)], values[Math.floor(values.length * 0.98)]);
    }
  }
  if (xs.length === 0) return { center: [0, 0, 0], radius: 0.3 };
  const [x0, x1, y0, y1] = [Math.min(...xs), Math.max(...xs), Math.min(...ys), Math.max(...ys)];
  return { center: [(x0 + x1) / 2, (y0 + y1) / 2, 0], radius: Math.max(0.15, Math.hypot(x1 - x0, y1 - y0) / 2) };
}

/**
 * Where the patient sits: a compass direction from `center`, in radians in the table
 * frame, and what it was taken from.
 *
 * Fingers point away from the person whose hand it is, so the patient sits behind
 * the tested hand: opposite the direction from the wrist to the middle knuckle,
 * seen from above and averaged over the timed part (or over the whole recording
 * while the timed part is not known). The line of the Box and Blocks partition,
 * which runs toward the patient, gives nearly the same direction. If too little of
 * the hand was seen, or it pointed in no
 * consistent direction, the patient is assumed to sit across the table from the
 * cameras, opposite the mean of their directions. If no camera is placed in 3D
 * either, or the cameras' directions cancel out, the patient is put along the table frame's x axis, on the far side of
 * the working area from the reference camera.
 * @param {RecordingModel} model
 * @param {[number, number, number]} center
 * @returns {{azimuth: number, from: 'hand'|'cameras'|'nothing'}}
 */
export function patientSide(model, center) {
  if (model.skeleton && model.tested !== null) {
    const { t0, dt, samples } = model.skeleton;
    const trial = model.result.task?.trial;
    const first = trial?.start != null ? Math.max(0, Math.ceil((trial.start - t0) / dt)) : 0;
    const last = trial?.end != null ? Math.min(samples - 1, Math.floor((trial.end - t0) / dt)) : samples - 1;
    let [x, y, n] = [0, 0, 0];
    for (let sample = first; sample <= last; sample++) {
      const wrist = positionAt(model, sample, model.tested, WRIST);
      const knuckle = wrist && positionAt(model, sample, model.tested, MIDDLE_KNUCKLE);
      const length = knuckle ? Math.hypot(knuckle[0] - wrist[0], knuckle[1] - wrist[1]) : 0;
      if (length > 0) {
        x += (knuckle[0] - wrist[0]) / length;
        y += (knuckle[1] - wrist[1]) / length;
        n += 1;
      }
    }
    if (n >= POINTING_SAMPLES && Math.hypot(x, y) >= STEADY_POINTING * n) return { azimuth: Math.atan2(-y, -x), from: 'hand' };
  }
  let [x, y] = [0, 0];
  for (const camera of model.cameras) {
    if (!camera.position) continue;
    const away = Math.hypot(camera.position[0] - center[0], camera.position[1] - center[1]);
    if (away > 0) {
      x += (camera.position[0] - center[0]) / away;
      y += (camera.position[1] - center[1]) / away;
    }
  }
  // Two cameras facing each other across the table point to no side.
  if (Math.hypot(x, y) > 0.1) return { azimuth: Math.atan2(-y, -x), from: 'cameras' };
  return { azimuth: 0, from: 'nothing' };
}

/**
 * @param {object} [options]
 * @param {() => void} [options.onSize]  Switch between the small view and the large one. When given, the view has a
 *   button for it, which `setLarge` labels.
 */
export function createScene3d({ onSize } = {}) {
  const canvas = h('canvas', { class: 'pane__canvas', role: 'img',
    'aria-label': 'The tracked hand, the test equipment and the cameras over the table, seen from a side you choose' });
  const message = h('p', { class: 'pane__message', hidden: true });
  const button = (label, onclick, name = label) => h('button', { class: 'pane__button', type: 'button', 'aria-label': name, onclick }, label);
  // One list of the named views rather than a button each: with a view from every
  // camera they would not fit across a phone.
  const views = h('select', { class: 'pane__button', 'aria-label': 'View', onchange: (event) => look(event.target.value) });
  const resize = onSize && tip(button('Larger', onSize), '');
  const element = h('div', { class: 'pane pane--scene' },
    canvas, message,
    h('span', { class: 'pane__label' }, '3D view'),
    h('div', { class: 'pane__tools' },
      views,
      h('span', { class: 'pane__zoom' },
        button('+', () => zoomBy(1.25), 'Zoom in'),
        button('−', () => zoomBy(0.8), 'Zoom out')),
      resize),
    h('span', { class: 'pane__hint' }, `Drag to turn · ${WHEEL_ZOOM_HINT}`));

  /** @type {RecordingModel|null} */
  let model = null;
  let area = { center: [0, 0, 0], radius: 0.3 };
  /** Where the patient sits (`patientSide`). */
  let patient = { azimuth: 0, from: 'nothing' };
  let time = 0;
  // The viewpoint, as a compass direction around the center and a height angle, both in radians.
  let azimuth = 0;
  let elevation = PATIENT_EYE;
  let zoom = 1;

  /** The cameras that have a place in 3D: one that could not be related to the others has none. */
  const placed = () => model.cameras.filter((camera) => camera.position);

  /** The named views: an option value and its label for each. */
  function namedViews() {
    return [
      ['above', 'From above'],
      ['patient', 'From the patient\'s side'],
      ...placed().map((camera) => [`camera:${camera.serial}`, `From ${lowerFirst(camera.label)}`]),
    ];
  }

  /** List the named views, showing `chosen` (a view's value, or 'turned' once the view was dragged round). */
  function listViews(chosen) {
    const named = namedViews();
    views.replaceChildren(
      ...named.map(([value, label]) => h('option', { value, selected: value === chosen }, label)),
      h('option', { value: 'turned', disabled: true, hidden: true, selected: !named.some(([value]) => value === chosen) }, 'Turned by hand'));
  }

  /**
   * Turn to one of the named views. From above, the patient's side of the table is at
   * the bottom of the screen, so the patient's right is on the right; from a camera,
   * the view looks from that camera's position toward the middle of the working area.
   */
  function look(view) {
    const camera = placed().find((one) => view === `camera:${one.serial}`);
    if (camera) {
      const [dx, dy, dz] = [0, 1, 2].map((axis) => camera.position[axis] - area.center[axis]);
      azimuth = Math.atan2(dy, dx);
      elevation = Math.min(Math.PI / 2, Math.max(0, Math.atan2(dz, Math.hypot(dx, dy))));
    } else {
      azimuth = patient.azimuth;
      elevation = view === 'above' ? Math.PI / 2 : PATIENT_EYE;
    }
    views.value = view;
    draw();
  }

  function zoomBy(factor) {
    zoom = Math.min(8, Math.max(0.3, zoom * factor));
    draw();
  }

  function draw() {
    if (!model) return;
    const { ctx, width, height } = fitCanvas(canvas);
    if (width === 0) return;
    const scale = zoom * FILL * Math.min(width, height) / area.radius;
    const [sinA, cosA, sinE, cosE] = [Math.sin(azimuth), Math.cos(azimuth), Math.sin(elevation), Math.cos(elevation)];

    /** Table-frame meters to canvas position. */
    const project = (p) => {
      const [dx, dy, dz] = [p[0] - area.center[0], p[1] - area.center[1], p[2] - area.center[2]];
      const right = -sinA * dx + cosA * dy;
      const up = -sinE * cosA * dx - sinE * sinA * dy + cosE * dz;
      return [width / 2 + right * scale, height / 2 - up * scale];
    };
    const line = (points, close = false) => {
      ctx.beginPath();
      points.forEach((p, i) => {
        const [x, y] = project(p);
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      });
      if (close) ctx.closePath();
      ctx.stroke();
    };

    ctx.fillStyle = cssColor('--scene-ground');
    ctx.fillRect(0, 0, width, height);
    ctx.font = '12px system-ui, sans-serif';
    ctx.textBaseline = 'middle';

    // The table: a square of lines 10 cm apart around the working area.
    const reach = Math.ceil((area.radius * 2.5) / GRID_M) * GRID_M;
    const [gx, gy] = [Math.round(area.center[0] / GRID_M) * GRID_M, Math.round(area.center[1] / GRID_M) * GRID_M];
    ctx.strokeStyle = cssColor('--scene-grid');
    ctx.lineWidth = 1;
    for (let offset = -reach; offset <= reach + 1e-9; offset += GRID_M) {
      line([[gx + offset, gy - reach, 0], [gx + offset, gy + reach, 0]]);
      line([[gx - reach, gy + offset, 0], [gx + reach, gy + offset, 0]]);
    }

    // The cameras placed in 3D, each on a post down to the table. A camera outside the
    // picture, or under the buttons or the scale bar, is indicated by a pointer at the edge.
    // The camera the view looks from is left out: it would be in the middle of the
    // picture, over the equipment.
    // In a view too narrow for their names side by side, the cameras are drawn without them; the list of views names them.
    const named = width >= NAMES_PX;
    for (const camera of placed().filter((one) => views.value !== `camera:${one.serial}`)) {
      const [x, y] = project(camera.position);
      const inside = x > 12 && x < width - 12 && y > STRIP_PX && y < height - STRIP_PX;
      ctx.strokeStyle = ctx.fillStyle = cssColor('--scene-ink');
      if (inside) {
        ctx.setLineDash([3, 3]);
        line([camera.position, [camera.position[0], camera.position[1], 0]]);
        ctx.setLineDash([]);
        ctx.fillRect(x - 5, y - 4, 10, 8);
        // The name goes on whichever side has room for it.
        ctx.textAlign = x > width - 120 ? 'right' : 'left';
        if (named) ctx.fillText(camera.label, x + (x > width - 120 ? -9 : 9), y);
      } else {
        const edgeX = Math.min(width - 14, Math.max(14, x));
        const edgeY = Math.min(height - STRIP_PX, Math.max(STRIP_PX, y));
        const angle = Math.atan2(y - edgeY, x - edgeX);
        ctx.beginPath();
        ctx.moveTo(edgeX + 8 * Math.cos(angle), edgeY + 8 * Math.sin(angle));
        ctx.lineTo(edgeX + 6 * Math.cos(angle + 2.4), edgeY + 6 * Math.sin(angle + 2.4));
        ctx.lineTo(edgeX + 6 * Math.cos(angle - 2.4), edgeY + 6 * Math.sin(angle - 2.4));
        ctx.fill();
        ctx.textAlign = edgeX > width / 2 ? 'right' : 'left';
        if (named) ctx.fillText(camera.label, edgeX + (edgeX > width / 2 ? -12 : 12), edgeY);
      }
    }

    // The test equipment.
    const { sites, outlines } = apparatusParts(model);
    ctx.strokeStyle = ctx.fillStyle = cssColor('--scene-equipment');
    ctx.lineWidth = 1.5;
    for (const outline of outlines) line(outline, true);
    ctx.textAlign = 'center';
    sites.forEach((site, i) => {
      const [x, y] = project(site);
      ctx.beginPath();
      ctx.arc(x, y, 3, 0, 2 * Math.PI);
      ctx.stroke();
      if (scale * area.radius > 150) ctx.fillText(String(siteNumber(i)), x, y - 10);
    });

    // The hand at this moment, with the wrist's path over the last second behind it.
    const sample = model.skeleton && model.tested !== null ? sampleAt(model.skeleton, time) : -1;
    const wrist = sample >= 0 ? positionAt(model, sample, model.tested, WRIST) : null;
    message.hidden = wrist !== null;
    if (sample >= 0) {
      const steps = Math.round(TRAIL_S / model.skeleton.dt);
      ctx.strokeStyle = cssColor('--scene-trail');
      ctx.lineWidth = 2;
      for (let back = Math.min(steps, sample); back > 0; back--) {
        const from = positionAt(model, sample - back, model.tested, WRIST);
        const to = positionAt(model, sample - back + 1, model.tested, WRIST);
        if (!from || !to) continue;
        // Older parts of the path are fainter.
        ctx.globalAlpha = 1 - back / (steps + 1);
        line([from, to]);
      }
      ctx.globalAlpha = 1;
      if (wrist) {
        // A thin line straight down shows how high above the table the wrist is.
        ctx.strokeStyle = cssColor('--scene-ink');
        ctx.lineWidth = 1;
        ctx.setLineDash([2, 3]);
        line([wrist, [wrist[0], wrist[1], 0]]);
        ctx.setLineDash([]);
      }
      drawHand(ctx,
        (point) => {
          const place = positionAt(model, sample, model.tested, point);
          return place && project(place);
        },
        (point) => styleAt(model, sample, model.tested, point),
        { size: Math.min(5, Math.max(2, scale * 0.004)), muted: false });
    }

    // A 10 cm bar: the scale is the same everywhere in the view and for the whole recording.
    const bar = GRID_M * scale;
    ctx.strokeStyle = ctx.fillStyle = cssColor('--scene-ink');
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(14, height - 16);
    ctx.lineTo(14 + bar, height - 16);
    ctx.stroke();
    ctx.textAlign = 'left';
    ctx.fillText('10 cm', 20 + bar, height - 16);
  }

  let dragging = null;
  canvas.addEventListener('pointerdown', (event) => {
    dragging = { x: event.clientX, y: event.clientY };
    canvas.setPointerCapture(event.pointerId);
  });
  canvas.addEventListener('pointermove', (event) => {
    if (!dragging) return;
    azimuth -= (event.clientX - dragging.x) * 0.01;
    elevation = Math.min(Math.PI / 2, Math.max(0, elevation + (event.clientY - dragging.y) * 0.01));
    dragging = { x: event.clientX, y: event.clientY };
    views.value = 'turned';
    draw();
  });
  canvas.addEventListener('pointerup', () => { dragging = null; });
  canvas.addEventListener('wheel', (event) => {
    const factor = wheelZoom(event);
    if (factor !== null) zoomBy(factor);
  }, { passive: false });
  const stopWatching = onResize(canvas, draw);

  return {
    element,
    /**
     * Show a recording, or the same recording after it was analyzed again. The
     * view the user has chosen is kept in the second case.
     * @param {RecordingModel} next
     */
    setModel(next) {
      const first = model === null;
      model = next;
      message.textContent = model.skeleton && model.tested !== null
        ? 'Hand not tracked now' : 'No hand tracked';
      if (first) {
        area = workingArea(model);
        patient = patientSide(model, area.center);
        listViews('patient');
        look('patient');
      } else {
        listViews(views.value);
        draw();
      }
    },
    /** @param {number} t Seconds on the recording timeline. */
    showTime(t) {
      time = t;
      draw();
    },
    /** Label the size button for the view's current size. @param {boolean} large */
    setLarge(large) {
      if (!resize) return;
      resize.textContent = large ? 'Smaller' : 'Larger';
      resize.setAttribute('aria-label', large ? 'Make the 3D view smaller' : 'Make the 3D view larger');
      tip(resize, large ? 'Make the 3D view small again, with the videos large.' : 'Make the 3D view the large picture, with the videos small beside it.');
    },
    destroy: stopWatching,
  };
}
