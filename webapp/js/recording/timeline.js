/**
 * The recording against time, in two drawings that share one state.
 *
 * The strip is always on screen and always shows the whole recording: the timed
 * trial with a handle at each end, every event as a tick, how the hand was tracked,
 * the clinician's marks and the playhead. Its top lane chooses the part of the
 * recording the full timeline shows.
 *
 * The full timeline shows that part on fixed rows:
 *
 *   Timed trial    the part of the recording the score is taken from, with a handle
 *                  at each end that can be dragged; other attempts at the test, when
 *                  the recording holds more than one, as outlines on the same row
 *   Events         one row per kind; a mark at the best estimate of each event's time
 *                  and a faint bar over the span in which it could have happened. An
 *                  event that is listed but is not an item of the score (a block
 *                  thrown over, a carry by another hand) is drawn gray and struck
 *                  through, and the events that count are numbered without it.
 *   Cycles         each counted peg, block or turn, from the item before it to its own
 *                  event, numbered as the score counts; an uncertain one dashed
 *   Places         (optional) one thin row per hole, peg place or compartment
 *   Hand tracking  how the tested hand was followed; always shown
 *   Curves         one or two quantities against time, each on its own axis
 *   Your marks     moments and spans the clinician marked, once there is one
 *
 * Each drawing is made once per change onto one canvas. The playhead is a separate
 * element moved across it, so playing does not redraw anything.
 */

import { cssColor, fitCanvas, fixedCanvas, hatch, onResize, wheelZoom } from '../canvas.js';
import { h, popover, replace } from '../dom.js';
import { capitalize, eventLabel, formatNumber, formatSeconds, lowerFirst, siteNumber, siteWord } from '../format.js';
import { display } from '../store.js';
import { tip, tipLines } from '../tip.js';
import { statusWord } from '../trust.js';
import { CURVE_COLORS, axisOf, curveNumber, strokeCurve, ticksOf, valueAt } from './curves.js';
import { attemptsOf, trialWindow } from './model.js';
import { ONE_SCREEN } from './stage.js';

/** @typedef {import('./model.js').RecordingModel} RecordingModel */
/** @typedef {import('../types.js').Review} Review */
/** @typedef {import('../types.js').TestEvent} TestEvent */

/** Why a cycle carries a "?", for the readout under the pointer. */
const UNCERTAIN_CYCLE = 'Uncertain (?): its number may be in the wrong place. Its event was not seen happening, or it could have happened while the one before or after it did.';
const ROW = { axis: 18, trial: 26, events: 30, cycles: 20, site: 10, tracking: 16, curves: 140, marks: 24 };
const ROW_GAP = 6;
/** The minimum height of the curves, used when the tab is too short for their normal height. */
const CURVES_MIN = 48;
const STRIP = { window: 15, trial: 16, events: 12, tracking: 6, marks: 11 };
const STRIP_GAP = 3;
/** Room at both ends of the strip, so that a mark at the very start or end is not cut off. */
const EDGE = 12;
/** Room at each side of the full timeline for the figures of a curve's axis. */
const AXIS_ROOM = 44;
/** How close, in pixels, the pointer must be to a mark or handle to grab it. */
const REACH = 8;
/** Shortest timed trial a handle can be dragged to, in seconds. */
const MIN_TRIAL_S = 0.1;
/** Shortest part of the recording the full timeline zooms in to, in seconds. */
const MIN_VIEW_S = 1;
/** A press that moves less than this many pixels is a click, not a drag. */
const CLICK_PX = 4;
const FONT = '11px system-ui, sans-serif';

/** Shape and color of each kind of event. Kinds this app does not know get the last entry. */
const KINDS = {
  insert: { shape: 'down', color: '--event-a' },
  turn: { shape: 'circle', color: '--event-a' },
  transfer: { shape: 'diamond', color: '--event-a' },
  remove: { shape: 'up', color: '--event-b' },
  lift: { shape: 'up', color: '--event-b' },
  replace: { shape: 'square', color: '--event-c' },
  other: { shape: 'circle', color: '--event-c' },
};

const CONFIDENCE = {
  confirmed: 'Confirmed: two independent sources agree.',
  single: 'Seen by one source only.',
  inferred: 'Not seen happening; worked out from what was seen before and after.',
};
const CONFIDENCE_SHORT = { confirmed: 'Confirmed', single: 'Seen by one source', inferred: 'Worked out, not seen' };
/** A detector remark that repeats the line naming the camera. */
const ONE_CAMERA_REMARK = 'seen by one camera only';

/** How each way of tracking is filled. "not tracked" is left empty. */
const TRACKING = {
  'two cameras': { pattern: null, color: '--track' },
  'one camera': { pattern: 'diagonal', color: '--track' },
  interpolated: { pattern: 'dots', color: '--track' },
  uncertain: { pattern: 'cross', color: '--grayed' },
};
const TRACKING_LABELS = {
  'two cameras': 'Seen by both cameras',
  'one camera': 'Seen by one camera',
  interpolated: 'Filled in across a short gap',
  uncertain: 'Tracked, but uncertain',
  'not tracked': 'Not tracked',
};

/** How the two kinds of phase are filled behind the curves. */
const PHASES = {
  movement: { pattern: null, color: '--phase-move' },
  handling: { pattern: 'diagonal', color: '--phase-handle' },
};
const PHASE_LABELS = { movement: 'Moving', handling: 'Handling' };

const ROW_TIPS = {
  trial: 'The part of the recording the score is taken from. Drag a handle to move its start or its end.',
  events: 'A mark at the best estimate of each event\'s time, on a faint bar over the span in which it could have happened. Select one to read about it.',
  cycles: 'Each counted item, from the item before it to its own event, numbered as the score counts. A dashed one with "?" is uncertain: its number may be in the wrong place.',
  sites: 'What was seen at each place of the equipment through the recording.',
  tracking: 'How the tested hand was followed: solid where both cameras saw it, hatched where one did, dotted where a short gap was filled in.',
  marks: 'The moments and spans you marked. Select one to go there.',
};

const patterns = new Map();

function fillOf(ctx, { pattern, color }) {
  if (!pattern) return cssColor(color);
  const key = `${pattern} ${color}`;
  if (!patterns.has(key)) patterns.set(key, hatch(ctx, pattern, cssColor(color)));
  return patterns.get(key);
}

/**
 * How the states of a place are filled. The detectors name their own states
 * ("filled", "face B up"); the names that mean "could not be seen" are hatched
 * gray, those that mean "nothing there" are left empty, and the rest get the tones
 * in order.
 */
function stateFills(names) {
  const fills = new Map();
  const tones = ['--state-1', '--state-2', '--state-3'];
  let next = 0;
  for (const name of [...names].sort()) {
    if (/^(unknown|cannot tell|not seen)$/i.test(name)) fills.set(name, { pattern: 'diagonal', color: '--grayed' });
    else if (/^(empty|peg absent|free)$/i.test(name)) fills.set(name, null);
    else fills.set(name, { pattern: null, color: tones[next++ % tones.length] });
  }
  return fills;
}

/** Whether an event counts toward the score; the detector flags one that does not. */
function counts(event) {
  return event.evidence.counted !== false;
}

/**
 * @param {boolean} [counted]  False for an event that does not count toward the score: it is
 *   drawn hollow, gray and struck through, however it was seen.
 */
function drawEventMark(ctx, x, y, kind, confidence, counted = true) {
  const { shape, color } = KINDS[kind] ?? KINDS.other;
  const r = 5.5;
  ctx.save();
  ctx.beginPath();
  if (shape === 'circle') {
    ctx.arc(x, y, r, 0, 2 * Math.PI);
  } else if (shape === 'square') {
    ctx.rect(x - r, y - r, 2 * r, 2 * r);
  } else if (shape === 'diamond') {
    ctx.moveTo(x, y - r - 1);
    ctx.lineTo(x + r + 1, y);
    ctx.lineTo(x, y + r + 1);
    ctx.lineTo(x - r - 1, y);
    ctx.closePath();
  } else {
    // A triangle, pointing up for something taken out and down for something put in.
    const point = shape === 'up' ? -1 : 1;
    ctx.moveTo(x, y + point * (r + 1));
    ctx.lineTo(x + r + 1, y - point * r);
    ctx.lineTo(x - r - 1, y - point * r);
    ctx.closePath();
  }
  // Confirmed: solid. Seen once: outline. Inferred: gray dotted outline. Not counted: gray outline, struck through.
  const ink = cssColor(confidence === 'inferred' || !counted ? '--grayed' : color);
  ctx.fillStyle = confidence === 'confirmed' && counted ? ink : cssColor('--surface');
  ctx.strokeStyle = ink;
  ctx.lineWidth = 1.8;
  if (confidence === 'inferred' && counted) ctx.setLineDash([2, 2]);
  ctx.fill();
  ctx.stroke();
  if (!counted) {
    ctx.beginPath();
    ctx.moveTo(x - r - 2, y + r + 2);
    ctx.lineTo(x + r + 2, y - r - 2);
    ctx.stroke();
  }
  ctx.restore();
}

function drawHandle(ctx, x, top, height, byClinician) {
  ctx.save();
  ctx.fillStyle = cssColor(byClinician ? '--accent' : '--surface');
  ctx.strokeStyle = cssColor('--accent');
  ctx.lineWidth = 1.5;
  ctx.beginPath();
  ctx.roundRect(x - 4, top, 8, height, 3);
  ctx.fill();
  ctx.stroke();
  ctx.restore();
}

/** The outline of an attempt at the test that is not the one scored. */
function drawOtherAttempt(ctx, x, top, width, height) {
  ctx.save();
  ctx.strokeStyle = cssColor('--muted');
  ctx.setLineDash([4, 3]);
  ctx.beginPath();
  ctx.roundRect(x, top, width, height, 3);
  ctx.stroke();
  ctx.restore();
}

/** A marked moment as a flag; a marked span as a bar between two posts. */
function drawMark(ctx, x, top, height, xEnd = null) {
  ctx.save();
  ctx.strokeStyle = ctx.fillStyle = cssColor('--mark');
  ctx.lineWidth = 1.5;
  const post = (at) => {
    ctx.beginPath();
    ctx.moveTo(at, top + height);
    ctx.lineTo(at, top + 1);
    ctx.stroke();
  };
  post(x);
  if (xEnd === null) {
    const flag = Math.min(8, height * 0.4);
    ctx.beginPath();
    ctx.moveTo(x, top + 1);
    ctx.lineTo(x + flag, top + 1 + flag / 2);
    ctx.lineTo(x, top + 1 + flag);
    ctx.closePath();
    ctx.fill();
  } else {
    post(xEnd);
    ctx.globalAlpha = 0.25;
    ctx.fillRect(x, top + 1, xEnd - x, Math.max(3, height * 0.4));
  }
  ctx.restore();
}

/** A mark in a few words: its kind, its label, or both. */
export function markText(mark) {
  return [mark.kind, mark.label].filter(Boolean).join(': ');
}

/**
 * Where the timed trial starts and ends and who set each end, as one sentence.
 * @param {RecordingModel} model
 * @param {Review} review
 */
export function trialStatement(model, review) {
  const window = trialWindow(model, review);
  const source = (edge) => (review[`trial_${edge}_s`] === null ? 'found by the software' : 'set by you');
  const side = (edge, value) => (value === null ? `no ${edge} yet` : `${edge === 'start' ? 'starts' : 'ends'} at ${formatSeconds(value)} (${source(edge)})`);
  if (window.start === null && window.end === null) return 'Timed trial: none yet. Set its start and its end where the playhead is.';
  if (window.start === null || window.end === null) return `Timed trial: ${side('start', window.start)}, ${side('end', window.end)}.`;
  const sources = source('start') === source('end') ? `both ${source('start')}` : `start ${source('start')}, end ${source('end')}`;
  return `Timed trial: ${formatSeconds(window.start)} to ${formatSeconds(window.end)}, ${sources}.`;
}

/**
 * @param {object} handlers
 * @param {(t: number) => void} handlers.onSeek          Move the playhead.
 * @param {() => void} handlers.onPause                  Stop playback (an event, a cycle or a mark was selected).
 * @param {(scrubbing: boolean) => void} handlers.onScrub  A drag of the playhead began or ended.
 * @param {(patch: Partial<Review>) => void} handlers.onTrial  The clinician changed the trial's start or end.
 * @param {(edge: 'start'|'end') => void} handlers.onTrialEdge  Put that end of the trial where the playhead is.
 * @returns {{strip: HTMLElement, element: HTMLElement, legend: HTMLElement,
 *   setData: (model: RecordingModel, review: Review) => void, setTime: (t: number) => void,
 *   plot: (key: string) => void, report: (text: string, failed?: boolean) => void, redraw: () => void, fit: () => void, destroy: () => void}}
 */
export function createTimeline({ onSeek, onPause, onScrub, onTrial, onTrialEdge }) {
  /** @type {RecordingModel} */
  let model;
  /** @type {Review} */
  let review;
  let time = 0;
  /**
   * Events with their number among the events of their kind that count: {event, number, of}.
   * `number` is null for an event that does not count.
   */
  let items = [];
  /**
   * Kinds of event whose events in this recording went to more than one place. Only
   * their titles name the place: when every carry goes to compartment 2, repeating
   * that in every title adds nothing. The details of a selected event always name it.
   */
  let placesVary = new Set();
  let selected = null;
  /** A trial handle being held: which end, where it is now, and whether it has been moved. */
  let dragging = null;
  let scrubbing = false;
  /** The part of the recording the full timeline shows; null for all of it. */
  let view = null;
  /** A drag in the top lane of the strip: {mode: 'new'|'pan'|'from'|'to', x, t, now, t0, t1, moved}. */
  let choosing = null;
  /** The curves shown, with the axis of each: {curve, axis, color}. */
  let plotted = [];

  // ---- the two drawings ------------------------------------------------------

  /** One canvas with the stretch of time it shows across its width. */
  function surface(canvas, { strip }) {
    const s = {
      canvas,
      strip,
      width: 0,
      rows: [],
      playhead: h('div', { class: 'timeline__playhead' }),
      tooltip: h('div', { class: 'timeline__tooltip', hidden: true }),
      from: () => (strip ? 0 : view?.t0 ?? 0),
      to: () => (strip ? model.duration : view?.t1 ?? model.duration),
      left: () => (strip ? EDGE : AXIS_ROOM),
      right: () => (strip || plotted.length < 2 ? EDGE : AXIS_ROOM),
      plot: () => Math.max(1, s.width - s.left() - s.right()),
      xOf: (t) => s.left() + ((t - s.from()) / Math.max(1e-9, s.to() - s.from())) * s.plot(),
      tOf: (x) => Math.min(model.duration, Math.max(0, s.from() + ((x - s.left()) / s.plot()) * (s.to() - s.from()))),
    };
    return s;
  }

  const stripCanvas = h('canvas', { class: 'strip__canvas', tabindex: 0, role: 'slider', 'aria-label': 'Position in the recording', 'aria-valuemin': 0 });
  const fullCanvas = h('canvas', { class: 'timeline__canvas', role: 'img',
    'aria-label': 'The timeline: the timed trial, the events, how the hand was tracked, and the curves chosen. The events are listed under it.' });
  const strip = surface(stripCanvas, { strip: true });
  const full = surface(fullCanvas, { strip: false });
  const cursor = h('div', { class: 'timeline__cursor', hidden: true });

  const stripElement = h('div', { class: 'strip no-print' }, h('div', { class: 'strip__track' }, stripCanvas, strip.playhead, strip.tooltip));

  const labels = h('div', { class: 'timeline__labels' });
  const pickers = h('div', { class: 'timeline__group' });
  const filters = h('div', { class: 'timeline__group' });
  // Rows that are switched on once and then left alone go in a small menu, so that the curves and the kinds of
  // event fit on one line above the timeline.
  const rowChoices = h('div', { class: 'timeline__rows' });
  const rowsMenu = popover('Rows', rowChoices, { align: 'left', tipText: 'Which further rows the timeline shows.' });
  const trialTools = h('div', { class: 'timeline__group' });
  const zoomTools = h('div', { class: 'timeline__group' });
  const problem = h('span', { class: 'confirmation', role: 'status' });
  const statement = h('p', { class: 'timeline__statement' });
  const detail = h('div', { class: 'timeline__detail' });
  const legend = h('div', { class: 'legend' });
  const list = h('div', { class: 'timeline__events' });
  const under = h('div', { class: 'timeline__under' }, statement, trialTools, problem);
  const element = h('section', { class: 'timeline', 'aria-label': 'Timeline' },
    h('div', { class: 'timeline__toolbar' }, pickers, filters, rowsMenu, zoomTools),
    h('div', { class: 'timeline__body' }, labels, h('div', { class: 'timeline__track' }, fullCanvas, cursor, full.playhead, full.tooltip)),
    under,
    detail, list);

  const task = () => model.result.task ?? {};
  const events = () => task().events ?? [];
  const siteStates = () => task().site_states ?? {};
  const testedHand = () => model.result.hands?.[model.tested] ?? null;
  // A cycle whose start is not known (the first, without a start of the timed trial) is drawn from the earliest
  // time its closing event could have happened.
  const cycles = () => (model.result.cycles ?? []).map((cycle) => ({ ...cycle, t0: cycle.t0 ?? cycle.earliest ?? cycle.t1, open: cycle.t0 == null }));
  const phases = () => model.result.phases ?? [];
  const marks = () => [...review.marks].sort((a, b) => a.t - b.t);

  /** Start and end of the trial as drawn: the handle being dragged wins over the stored value. */
  function trial() {
    const stored = trialWindow(model, review);
    return dragging ? { ...stored, [dragging.edge]: dragging.value } : stored;
  }

  /** The curves chosen, as far as this recording has them: the first on the left axis, the second on the right. */
  function choosePlotted() {
    const chosen = display.get().curves.map((key) => model.curves.find((curve) => curve.key === key)).filter(Boolean).slice(0, 2);
    plotted = chosen.map((curve, i) => ({ curve, axis: axisOf(curve), color: CURVE_COLORS[i] }));
  }

  /**
   * How tall the curves are drawn. In the one-screen layout the tab has a fixed height and scrolls within itself;
   * the curves then shrink, down to a minimum, so that they stay in view under the rows of events.
   * @param {number} others  The height of every other row, with the gaps between all of them.
   */
  function curvesHeight(others) {
    const pane = element.parentElement;
    if (!pane || pane.clientHeight === 0 || !window.matchMedia(ONE_SCREEN).matches) return ROW.curves;
    const style = getComputedStyle(pane);
    const above = fullCanvas.getBoundingClientRect().top - element.getBoundingClientRect().top;
    // The line under the rows (what the trial is, and the buttons that set it) stays fully in view too.
    const below = under.offsetHeight + parseFloat(getComputedStyle(under).marginTop);
    const room = pane.clientHeight - parseFloat(style.paddingTop) - parseFloat(style.paddingBottom) - above - others - below;
    return Math.max(CURVES_MIN, Math.min(ROW.curves, Math.floor(room)));
  }

  function layout() {
    choosePlotted();
    const hidden = display.get().hiddenEventKinds;
    const kinds = [...new Set(events().map((event) => event.kind))].filter((kind) => !hidden.includes(kind));
    const sites = Object.keys(siteStates());
    const marked = review.marks.length > 0;
    full.rows = [
      { key: 'axis', label: 'Seconds', height: ROW.axis },
      { key: 'trial', label: 'Timed trial', height: ROW.trial },
      ...kinds.map((kind) => ({ key: 'events', kind, label: eventLabel(kind), height: ROW.events })),
      ...(cycles().length > 0 && display.get().cycleRow ? [{ key: 'cycles', label: 'Cycles', height: ROW.cycles }] : []),
      ...(sites.length > 0 && display.get().siteLanes
        ? [{ key: 'sites', label: `Each ${siteWord(task().task)}`, height: ROW.site * sites.length }] : []),
      { key: 'tracking', label: 'Hand tracking', height: ROW.tracking },
      ...(plotted.length > 0 ? [{ key: 'curves', height: ROW.curves }] : []),
      ...(marked ? [{ key: 'marks', label: 'Your marks', height: ROW.marks }] : []),
    ];
    const curves = full.rows.find((row) => row.key === 'curves');
    if (curves) curves.height = curvesHeight(full.rows.reduce((sum, row) => sum + row.height + ROW_GAP, -ROW_GAP) - curves.height);
    strip.rows = [
      { key: 'window', height: STRIP.window },
      { key: 'trial', height: STRIP.trial },
      { key: 'allEvents', height: STRIP.events },
      { key: 'tracking', height: STRIP.tracking },
      ...(marked ? [{ key: 'marks', height: STRIP.marks }] : []),
    ];
    for (const [s, gap] of [[full, ROW_GAP], [strip, STRIP_GAP]]) {
      let top = 0;
      for (const row of s.rows) {
        row.top = top;
        top += row.height + gap;
      }
      s.canvas.style.height = `${top - gap}px`;
    }
    replace(labels, full.rows.map((row) => {
      const style = `height: ${row.height}px; margin-bottom: ${ROW_GAP}px`;
      if (row.key !== 'curves') return tip(h('div', { class: 'timeline__label', style }, row.label), ROW_TIPS[row.key]);
      return h('div', { class: 'timeline__label timeline__label--curves', style }, plotted.map(({ curve, color }) => tip(
        h('div', { class: 'timeline__curve-name' }, h('span', { class: 'timeline__swatch', style: `background: var(${color})` }),
          h('span', null, curve.label, h('span', { class: 'muted' }, ` (${curve.unit})`))),
        () => curveTip(curve))));
    }));

    const byKind = new Map();
    for (const event of [...events()].sort((a, b) => a.time - b.time)) {
      byKind.set(event.kind, [...(byKind.get(event.kind) ?? []), event]);
    }
    items = [...byKind.values()].flatMap((group) => {
      const counted = group.filter(counts);
      return group.map((event) => ({ event, number: counts(event) ? counted.indexOf(event) + 1 : null, of: counted.length }));
    });
    placesVary = new Set([...byKind].filter(([, group]) => new Set(group.map((event) => event.site).filter((site) => site !== null)).size > 1)
      .map(([kind]) => kind));
    // After a new analysis the events are new objects; the selection follows by kind
    // and number, and an event that does not count by its time.
    if (selected) {
      const { event, number } = selected;
      selected = items.find((item) => item.event.kind === event.kind && item.number === number
        && (number !== null || item.event.time === event.time)) ?? null;
    }
  }

  // ---- drawing ---------------------------------------------------------------

  function drawAxis(ctx, s, row, bottom) {
    const perPixel = (s.to() - s.from()) / s.plot();
    const step = [0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 30, 60].find((candidate) => candidate / perPixel >= 46) ?? 120;
    ctx.fillStyle = cssColor('--muted');
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    for (let t = Math.ceil(s.from() / step - 1e-6) * step; t <= s.to() + 1e-6; t += step) {
      const x = Math.round(s.xOf(t)) + 0.5;
      ctx.strokeStyle = cssColor('--line');
      ctx.beginPath();
      ctx.moveTo(x, row.top + row.height - 3);
      ctx.lineTo(x, bottom);
      ctx.stroke();
      ctx.fillText(formatNumber(Number(t.toFixed(2))), x, row.top + 7);
    }
  }

  /** The top lane of the strip: the seconds, and over them the part the full timeline shows. */
  function drawWindow(ctx, s, row) {
    drawAxis(ctx, s, row, row.top + row.height);
    const shown = choosing?.mode === 'new' && choosing.moved ? { t0: Math.min(choosing.t, choosing.now), t1: Math.max(choosing.t, choosing.now) } : view;
    if (!shown) return;
    const [x0, x1] = [s.xOf(shown.t0), s.xOf(shown.t1)];
    // Everything outside the part shown is dimmed in every lane.
    ctx.fillStyle = cssColor('--strip-dim');
    ctx.fillRect(0, 0, x0, s.canvas.clientHeight);
    ctx.fillRect(x1, 0, s.width - x1, s.canvas.clientHeight);
    ctx.strokeStyle = cssColor('--accent');
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.roundRect(x0 + 0.5, row.top + 0.5, Math.max(2, x1 - x0 - 1), row.height - 1, 3);
    ctx.stroke();
  }

  /** The attempts at the test that are not the scored one; none unless the recording holds several. */
  function otherAttempts() {
    const attempts = attemptsOf(model, review);
    return attempts.length > 1 ? attempts.filter((attempt) => !attempt.scored) : [];
  }

  function drawTrial(ctx, s, row) {
    const { start, end } = trial();
    const result = task().trial;
    const inset = s.strip ? 3 : 6;
    ctx.textBaseline = 'middle';
    ctx.textAlign = 'center';
    for (const attempt of otherAttempts()) {
      const [x, w] = [s.xOf(attempt.from), s.xOf(attempt.to) - s.xOf(attempt.from)];
      drawOtherAttempt(ctx, x, row.top + inset, w, row.height - 2 * inset);
      // Named in full where there is room, by its number alone where there is not.
      const name = [`Attempt ${attempt.number}`, String(attempt.number)].find((text) => ctx.measureText(text).width < w - 8);
      ctx.fillStyle = cssColor('--muted');
      if (name && !s.strip) ctx.fillText(name, x + w / 2, row.top + row.height / 2);
    }
    if (start === null && end === null) {
      ctx.fillStyle = cssColor('--muted');
      ctx.textAlign = 'left';
      ctx.fillText('No timed trial yet.', s.left(), row.top + row.height / 2);
      return;
    }
    if (start !== null && end !== null) {
      ctx.fillStyle = cssColor('--accent-soft');
      ctx.strokeStyle = cssColor('--accent');
      ctx.beginPath();
      ctx.roundRect(s.xOf(start), row.top + inset, s.xOf(end) - s.xOf(start), row.height - 2 * inset, 3);
      ctx.fill();
      ctx.stroke();
      ctx.fillStyle = cssColor('--ink');
      ctx.textAlign = 'center';
      // Named where the part of it in view has the room.
      const [from, to] = [Math.max(s.xOf(start), s.left()), Math.min(s.xOf(end), s.left() + s.plot())];
      if (to - from > 90 && !s.strip) ctx.fillText(formatSeconds(end - start), (from + to) / 2, row.top + row.height / 2 + 0.5);
    }
    // Where the analysis could only narrow an end down to a span, the span is hatched.
    for (const [edge, span] of [['start', result?.start_span], ['end', result?.end_span]]) {
      if (!span || review[`trial_${edge}_s`] !== null || span[1] - span[0] <= 0) continue;
      ctx.fillStyle = fillOf(ctx, { pattern: 'diagonal', color: '--accent' });
      ctx.fillRect(s.xOf(span[0]), row.top + 2, s.xOf(span[1]) - s.xOf(span[0]), row.height - 4);
    }
    if (start !== null) drawHandle(ctx, s.xOf(start), row.top, row.height, review.trial_start_s !== null || dragging?.edge === 'start');
    if (end !== null) drawHandle(ctx, s.xOf(end), row.top, row.height, review.trial_end_s !== null || dragging?.edge === 'end');
  }

  function drawEvents(ctx, s, row) {
    const middle = row.top + 19;
    let labelEnd = -Infinity;
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    for (const item of items.filter((it) => it.event.kind === row.kind)) {
      const { event } = item;
      const x = s.xOf(event.time);
      const { color } = KINDS[event.kind] ?? KINDS.other;
      ctx.globalAlpha = 0.28;
      ctx.fillStyle = cssColor(event.confidence === 'inferred' || !counts(event) ? '--grayed' : color);
      ctx.fillRect(s.xOf(event.earliest), middle - 3, Math.max(1, s.xOf(event.latest) - s.xOf(event.earliest)), 6);
      ctx.globalAlpha = 1;
      drawEventMark(ctx, x, middle, event.kind, event.confidence, counts(event));
      if (item === selected) {
        ctx.strokeStyle = cssColor('--ink');
        ctx.lineWidth = 1.5;
        ctx.strokeRect(x - 9.5, middle - 9.5, 19, 19);
      }
      // The number, with "!" when the event carries a remark. Skipped where numbers
      // would run together, and for an event that does not count, which has none.
      if (item.number === null) continue;
      const text = `${item.number}${event.flags.length ? '!' : ''}`;
      const half = ctx.measureText(text).width / 2;
      if (x - half > labelEnd + 2) {
        ctx.fillStyle = cssColor('--ink');
        ctx.fillText(text, x, row.top + 5);
        labelEnd = x + half;
      }
    }
  }

  /** Every event of the recording as a tick, whatever its kind, including those hidden on the full timeline. */
  function drawAllEvents(ctx, s, row) {
    for (const item of items) {
      const { event } = item;
      const gray = event.confidence === 'inferred' || !counts(event);
      ctx.fillStyle = cssColor(gray ? '--grayed' : (KINDS[event.kind] ?? KINDS.other).color);
      const x = Math.round(s.xOf(event.time));
      // An event that does not count is half as tall.
      const height = counts(event) ? row.height : row.height / 2;
      ctx.fillRect(x - 1, row.top + row.height - height, item === selected ? 3 : 2, height);
    }
  }

  function drawCycles(ctx, s, row) {
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    cycles().forEach((cycle, i) => {
      const [x, w] = [s.xOf(cycle.t0), Math.max(2, s.xOf(cycle.t1) - s.xOf(cycle.t0))];
      ctx.save();
      // Two alternating tones, so that neighbors can be told apart.
      ctx.fillStyle = cssColor(i % 2 ? '--cycle-a' : '--cycle-b');
      ctx.strokeStyle = cssColor('--line-strong');
      if (cycle.uncertain) ctx.setLineDash([3, 2]);
      ctx.beginPath();
      ctx.rect(x + 0.5, row.top + 0.5, w - 1, row.height - 1);
      if (!cycle.uncertain) ctx.fill();
      ctx.stroke();
      ctx.restore();
      const text = `${cycle.n}${cycle.uncertain ? '?' : ''}`;
      if (ctx.measureText(text).width < w - 4) {
        ctx.fillStyle = cssColor(cycle.uncertain ? '--grayed' : '--ink');
        ctx.fillText(text, x + w / 2, row.top + row.height / 2 + 0.5);
      }
    });
  }

  function drawSites(ctx, s, row) {
    const states = siteStates();
    const fills = stateFills(new Set(Object.values(states).flat().map((run) => run[2])));
    ctx.textAlign = 'right';
    ctx.textBaseline = 'middle';
    Object.keys(states).forEach((site, i) => {
      const top = row.top + i * ROW.site;
      for (const [from, to, name] of states[site]) {
        const fill = fills.get(name);
        if (!fill) continue;
        ctx.fillStyle = fillOf(ctx, fill);
        ctx.fillRect(s.xOf(from), top + 1, s.xOf(to) - s.xOf(from), ROW.site - 2);
      }
    });
  }

  function drawTracking(ctx, s, row) {
    if (!s.strip) {
      ctx.strokeStyle = cssColor('--line-strong');
      ctx.setLineDash([3, 3]);
      ctx.beginPath();
      ctx.moveTo(s.xOf(0), row.top + row.height / 2 + 0.5);
      ctx.lineTo(s.xOf(model.duration), row.top + row.height / 2 + 0.5);
      ctx.stroke();
      ctx.setLineDash([]);
    }
    for (const [from, to, label] of testedHand()?.tracking ?? []) {
      if (label === 'not tracked') continue;
      const style = TRACKING[label] ?? TRACKING.uncertain;
      const [x, w] = [s.xOf(from), Math.max(1, s.xOf(Math.min(to, model.duration)) - s.xOf(from))];
      // On the strip there is no room for a hatch to be read: what both cameras saw is solid, the rest lighter.
      if (s.strip) {
        ctx.globalAlpha = style.pattern ? 0.4 : 1;
        ctx.fillStyle = cssColor(style.color);
        ctx.fillRect(x, row.top, w, row.height);
        ctx.globalAlpha = 1;
        continue;
      }
      ctx.fillStyle = cssColor('--surface');
      ctx.fillRect(x, row.top, w, row.height);
      ctx.fillStyle = fillOf(ctx, style);
      ctx.fillRect(x, row.top, w, row.height);
      if (style.pattern) {
        ctx.strokeStyle = cssColor(style.color);
        ctx.strokeRect(x + 0.5, row.top + 0.5, w - 1, row.height - 1);
      }
    }
  }

  /** Where a curve's values are drawn within its row. */
  function curveFrame(row) {
    const [top, bottom] = [row.top + 8, row.top + row.height - 8];
    return { top, bottom, yOf: (axis) => (value) => bottom - ((value - axis.lo) / (axis.hi - axis.lo)) * (bottom - top) };
  }

  /** The bands, lines and curves of the curve row; what is drawn in the margins comes after, unclipped. */
  function drawCurves(ctx, s, row) {
    const { top, bottom, yOf } = curveFrame(row);
    if (display.get().phaseBands) {
      for (const phase of phases()) {
        const fill = PHASES[phase.kind];
        if (!fill) continue;
        ctx.fillStyle = fillOf(ctx, fill);
        ctx.fillRect(s.xOf(phase.t0), top, Math.max(1, s.xOf(phase.t1) - s.xOf(phase.t0)), bottom - top);
      }
    }
    // The lines across belong to the first curve's axis.
    ctx.strokeStyle = cssColor('--line');
    ctx.lineWidth = 1;
    for (const tick of ticksOf(plotted[0].axis)) {
      const y = Math.round(yOf(plotted[0].axis)(tick)) + 0.5;
      ctx.beginPath();
      ctx.moveTo(s.left(), y);
      ctx.lineTo(s.left() + s.plot(), y);
      ctx.stroke();
    }
    // Under the curves: the movements that the measures were taken from.
    ctx.fillStyle = cssColor('--track');
    for (const [from, to] of model.result.curves?.units ?? []) ctx.fillRect(s.xOf(from), bottom + 3, Math.max(1, s.xOf(to) - s.xOf(from)), 3);
    // The second curve first, so that the first lies on top.
    for (const { curve, axis, color } of [...plotted].reverse()) {
      strokeCurve(ctx, curve, { xOf: s.xOf, yOf: yOf(axis), from: s.from(), to: s.to(), color });
    }
  }

  /** The figures of each curve's axis, in its color: the first at the left, the second at the right. The unit is shown with the curve's name. */
  function drawCurveAxes(ctx, s, row) {
    const { yOf } = curveFrame(row);
    ctx.textBaseline = 'middle';
    plotted.forEach(({ curve, axis, color }, i) => {
      const x = i === 0 ? s.left() - 6 : s.left() + s.plot() + 6;
      ctx.textAlign = i === 0 ? 'right' : 'left';
      ctx.fillStyle = cssColor(curve.status === 'unreliable' ? '--grayed' : color);
      for (const tick of ticksOf(axis)) ctx.fillText(formatNumber(tick), x, yOf(axis)(tick));
    });
  }

  function drawMarks(ctx, s, row) {
    const all = marks();
    ctx.textAlign = 'left';
    ctx.textBaseline = 'middle';
    all.forEach((mark, i) => {
      const x = s.xOf(mark.t);
      drawMark(ctx, x, row.top, row.height, mark.t_end != null ? s.xOf(mark.t_end) : null);
      if (s.strip) return;
      // The label gets the room up to the next mark.
      const room = (i + 1 < all.length ? s.xOf(all[i + 1].t) : s.width) - x - 14;
      let text = markText(mark);
      while (text.length > 1 && ctx.measureText(text).width > room) text = `${text.slice(0, -2)}…`;
      if (room > 12 && text) {
        ctx.fillStyle = cssColor('--ink');
        ctx.fillText(text, x + 11, row.top + row.height - 8);
      }
    });
  }

  function draw(s) {
    if (!model) return;
    const fitted = fitCanvas(s.canvas);
    const { ctx } = fitted;
    s.width = fitted.width;
    if (s.width === 0) return;
    ctx.clearRect(0, 0, s.width, fitted.height);
    ctx.font = FONT;
    ctx.lineWidth = 1;

    // What is drawn against time stays between the margins; the figures in the margins are drawn after.
    ctx.save();
    if (!s.strip) {
      ctx.beginPath();
      ctx.rect(s.left() - 6, 0, s.plot() + 12, fitted.height);
      ctx.clip();
    }
    // A light band through every row shows what lies inside the timed trial.
    const { start, end } = trial();
    if (start !== null && end !== null) {
      ctx.fillStyle = cssColor('--trial-band');
      ctx.fillRect(s.xOf(start), s.rows[1].top, s.xOf(end) - s.xOf(start), fitted.height - s.rows[1].top);
    }
    for (const row of s.rows) {
      ctx.save();
      if (row.key === 'axis') drawAxis(ctx, s, row, fitted.height);
      else if (row.key === 'trial') drawTrial(ctx, s, row);
      else if (row.key === 'events') drawEvents(ctx, s, row);
      else if (row.key === 'allEvents') drawAllEvents(ctx, s, row);
      else if (row.key === 'cycles') drawCycles(ctx, s, row);
      else if (row.key === 'sites') drawSites(ctx, s, row);
      else if (row.key === 'tracking') drawTracking(ctx, s, row);
      else if (row.key === 'curves') drawCurves(ctx, s, row);
      else if (row.key === 'marks') drawMarks(ctx, s, row);
      ctx.restore();
    }
    ctx.restore();
    const curveRow = s.rows.find((row) => row.key === 'curves');
    if (curveRow) drawCurveAxes(ctx, s, curveRow);
    // Drawn last, because it dims everything outside the part shown.
    if (s.strip) drawWindow(ctx, s, s.rows[0]);
    placePlayhead(s);
  }

  const drawBoth = () => {
    draw(strip);
    draw(full);
  };

  function placePlayhead(s) {
    if (s.width === 0) return;
    const x = s.xOf(time);
    s.playhead.hidden = x < s.left() - 1 || x > s.left() + s.plot() + 1;
    s.playhead.style.transform = `translateX(${x}px)`;
    if (s.strip) {
      s.canvas.setAttribute('aria-valuenow', time.toFixed(2));
      s.canvas.setAttribute('aria-valuetext', formatSeconds(time));
    }
  }

  // ---- the part of the recording shown ----------------------------------------

  function setView(t0, t1) {
    const span = Math.min(model.duration, Math.max(Math.min(MIN_VIEW_S, model.duration), t1 - t0));
    const from = Math.min(model.duration - span, Math.max(0, t0));
    view = span >= model.duration - 1e-6 ? null : { t0: from, t1: from + span };
    renderZoom();
    drawBoth();
  }

  /** Zoom the full timeline by a factor, keeping the moment `t` where it is on screen. */
  function zoomAt(factor, t) {
    const [from, to] = [full.from(), full.to()];
    const span = Math.max(Math.min(MIN_VIEW_S, model.duration), (to - from) / factor);
    const share = (t - from) / (to - from);
    setView(t - share * span, t - share * span + span);
  }

  function renderZoom() {
    const middle = () => (view && (time < view.t0 || time > view.t1) ? (view.t0 + view.t1) / 2 : time);
    const button = (text, name, help, onclick, disabled = false) => tip(h('button', { class: 'button button--small', type: 'button',
      'aria-label': name, disabled, onclick }, text), help);
    replace(zoomTools,
      button('+', 'Zoom in', 'Zoom in on the playhead. Ctrl or Cmd with the wheel zooms where the pointer is.', () => zoomAt(2, middle()),
        view !== null && view.t1 - view.t0 <= MIN_VIEW_S + 1e-6),
      button('−', 'Zoom out', 'Zoom out.', () => zoomAt(0.5, middle()), view === null),
      view !== null && button('Whole recording', 'Show the whole recording', 'Back to the whole recording.', () => {
        setView(0, model.duration);
        zoomTools.querySelector('button').focus();
      }));
  }

  // ---- words -----------------------------------------------------------------

  /** An event's name in the list: its kind with its number, or that it does not count. */
  function eventName(item) {
    return item.number === null ? `${eventLabel(item.event.kind)}, not counted` : `${eventLabel(item.event.kind)} ${item.number}`;
  }

  /** Where an event happened, as a person counts the places: "hole 3". */
  function place(event) {
    return `${siteWord(task().task)} ${siteNumber(event.site)}`;
  }

  function eventTitleText(item) {
    const { event } = item;
    return (item.number === null ? eventName(item) : `${eventName(item)} of ${item.of}`)
      + (event.site !== null && placesVary.has(event.kind) ? `, ${place(event)}` : '');
  }

  /** When an event happened, with the span in which it could have happened where that is all that is known. */
  function eventTime(event) {
    return event.earliest < event.latest
      ? `At about ${formatSeconds(event.time)}; it could have happened between ${formatSeconds(event.earliest)} and ${formatSeconds(event.latest)}.`
      : `At ${formatSeconds(event.time)}.`;
  }

  /**
   * An event in plain statements: whether it counts and why not, when, where, who
   * saw it, how its time was found, and the detector's remarks on it. Of the
   * detector's evidence, only the cameras, the timing method and whether and why the
   * event counts are put into words; the rest are its working figures.
   * @param {TestEvent} event
   * @returns {string[]}
   */
  function eventStatements(event) {
    const seen = model.cameras.filter((camera) => event.evidence.seen_by?.includes(camera.serial));
    // A camera is named only for an event it saw happen; otherwise the event is described as confirmed, seen once or worked out.
    const byCamera = event.confidence !== 'inferred' && seen.length > 0;
    const only = seen.length < model.cameras.length ? ' only' : '';
    const why = event.evidence.why_not_counted;
    return [
      !counts(event) && (why ? `Not counted in the score: ${why}.` : 'Not counted in the score.'),
      eventTime(event),
      event.site !== null && `${capitalize(place(event))}.`,
      !byCamera ? CONFIDENCE[event.confidence] ?? capitalize(event.confidence)
        : model.cameras.length === 1 ? 'Seen by the camera.'
          : `Seen by ${seen.map((camera) => lowerFirst(camera.label)).join(' and ')}${only}.`,
      event.evidence.timed_by && `Time taken from: ${event.evidence.timed_by}.`,
      ...event.flags.filter((flag) => !(byCamera && only && flag === ONE_CAMERA_REMARK)).map((flag) => `${capitalize(flag)}.`),
    ].filter(Boolean);
  }

  /** A curve explained: what it is, and how far it can be trusted with the reasons given. */
  function curveTip(curve) {
    return tipLines(curve.definition, curve.status !== 'measured' && `${capitalize(statusWord(curve.status))}: drawn ${
      curve.status === 'estimated' ? 'dashed' : 'gray'}.`, curve.status !== 'measured' && curve.reasons);
  }

  function renderDetail() {
    replace(detail, selected && h('div', { class: 'timeline__selected' },
      h('strong', null, eventTitleText(selected)), eventStatements(selected.event).map((sentence) => h('div', null, sentence))));
  }

  function choose(item) {
    selected = item;
    onPause();
    onSeek(item.event.time);
    renderDetail();
    drawBoth();
  }

  // ---- what is chosen above the rows -----------------------------------------

  /** A switch drawn as a chip: on or off, shown by its pressed state and a check mark, not by color alone. */
  function chip(text, pressed, help, onchange) {
    const button = tip(h('button', { class: 'chip', type: 'button', 'aria-pressed': String(pressed),
      onclick: () => {
        const next = button.getAttribute('aria-pressed') !== 'true';
        button.setAttribute('aria-pressed', String(next));
        onchange(next);
      } }, text), help);
    return button;
  }

  function renderPickers() {
    const groups = [...new Set(model.curves.map((curve) => curve.group))];
    const chosen = plotted.map(({ curve }) => curve.key);
    const picker = (slot, name, none) => {
      const select = h('select', { class: 'input input--small', 'aria-label': name,
        onchange: () => {
          const next = [plotted[0]?.curve.key ?? '', plotted[1]?.curve.key ?? ''];
          next[slot] = select.value;
          // The second curve moves up when the first is taken away.
          display.set({ curves: next.filter(Boolean) });
        } },
      h('option', { value: '' }, none),
      groups.map((group) => h('optgroup', { label: group || 'Other' }, model.curves.filter((curve) => curve.group === group)
        .map((curve) => h('option', { value: curve.key, selected: curve.key === chosen[slot], disabled: curve.key === chosen[1 - slot] },
        `${curve.label} (${curve.unit})`)))));
      const shown = () => model.curves.find((curve) => curve.key === select.value);
      tip(select, () => (shown() ? curveTip(shown()) ?? shown().label : slot === 0
        ? 'Choose what to draw against time.' : 'Draw a second curve on the same row, read against an axis of its own at the right.'));
      return h('label', { class: 'timeline__picker' },
        h('span', { class: 'timeline__swatch', style: `background: var(${CURVE_COLORS[slot]})` }), select);
    };
    const first = plotted.length > 0;
    replace(pickers, model.curves.length > 0 && [
      picker(0, 'Curve', 'No curve'),
      first && model.curves.length > 1 && picker(1, 'Second curve', 'Add a second curve'),
    ]);
  }

  function renderFilters() {
    const hidden = display.get().hiddenEventKinds;
    const kinds = [...new Set(events().map((event) => event.kind))];
    replace(filters,
      // Hiding the only kind would just empty the rows, so the choice is offered only when there are two or more kinds.
      kinds.length > 1 && kinds.map((kind) => chip(eventLabel(kind), !hidden.includes(kind), `Show or hide the row "${eventLabel(kind)}".`, (on) => {
        const others = display.get().hiddenEventKinds.filter((k) => k !== kind);
        display.set({ hiddenEventKinds: on ? others : [...others, kind] });
      })));
    replace(rowChoices,
      cycles().length > 0 && chip('Cycles', display.get().cycleRow, ROW_TIPS.cycles, (on) => display.set({ cycleRow: on })),
      phases().length > 0 && plotted.length > 0 && chip('Moving and handling', display.get().phaseBands,
        'Shade behind the curves when the hand was moving (plain) and when it was handling something (hatched).',
        (on) => display.set({ phaseBands: on })),
      Object.keys(siteStates()).length > 0 && chip(`Each ${siteWord(task().task)}`, display.get().siteLanes,
        `One thin row for each ${siteWord(task().task)}, showing what was seen there.`, (on) => display.set({ siteLanes: on })));
    rowsMenu.hidden = rowChoices.childElementCount === 0;
  }

  function renderTrial() {
    const edgeButton = (edge, text, help) => tip(h('button', { class: 'button button--small', type: 'button',
      onclick: () => {
        onTrial({ [`trial_${edge}_s`]: null });
        // The button is gone once its end is automatic again; the focus moves on.
        trialTools.querySelector('button').focus();
      } }, text), help);
    replace(trialTools,
      tip(h('button', { class: 'button button--small', type: 'button', onclick: () => onTrialEdge('start') }, 'Trial starts here'),
        'Start the timed trial at the playhead. Key: ['),
      tip(h('button', { class: 'button button--small', type: 'button', onclick: () => onTrialEdge('end') }, 'Trial ends here'),
        'End the timed trial at the playhead. Key: ]'),
      review.trial_start_s !== null && edgeButton('start', 'Automatic start', 'Take back the start you set; the software\'s own is used again.'),
      review.trial_end_s !== null && edgeButton('end', 'Automatic end', 'Take back the end you set; the software\'s own is used again.'));

    statement.textContent = trialStatement(model, review);
  }

  function renderLegend() {
    const sample = (paint, w = 22) => {
      const { canvas: picture, ctx } = fixedCanvas(w, 18);
      paint(ctx, w);
      return picture;
    };
    const entry = (picture, text) => h('span', { class: 'legend__entry' }, picture, text);
    const swatch = (fill) => sample((ctx, w) => {
      if (fill) {
        ctx.fillStyle = fillOf(ctx, fill);
        ctx.fillRect(1, 3, w - 2, 12);
      }
      ctx.strokeStyle = cssColor(fill ? fill.color : '--line-strong');
      ctx.strokeRect(1.5, 3.5, w - 3, 11);
    });
    const line = (dash, color) => sample((ctx, w) => {
      ctx.strokeStyle = cssColor(color);
      ctx.lineWidth = 1.5;
      ctx.setLineDash(dash);
      ctx.beginPath();
      ctx.moveTo(1, 9);
      ctx.lineTo(w - 1, 9);
      ctx.stroke();
    });
    const kinds = [...new Set(events().map((event) => event.kind))];
    const states = new Set(Object.values(siteStates()).flat().map((run) => run[2]));

    replace(legend,
      h('span', { class: 'legend__title' }, 'Timed trial'),
      entry(sample((ctx) => drawHandle(ctx, 11, 1, 16, false)), 'End found by the software'),
      entry(sample((ctx) => drawHandle(ctx, 11, 1, 16, true)), 'End set by you'),
      entry(swatch({ pattern: 'diagonal', color: '--accent' }), 'Span in which an end may lie'),
      otherAttempts().length > 0 && entry(sample((ctx, w) => drawOtherAttempt(ctx, 1.5, 3.5, w - 3, 11)), 'Another attempt, not scored'),
      kinds.length > 0 && [
        h('span', { class: 'legend__title' }, 'Events'),
        kinds.map((kind) => entry(sample((ctx) => drawEventMark(ctx, 11, 9, kind, 'confirmed')), eventLabel(kind))),
        entry(sample((ctx) => drawEventMark(ctx, 11, 9, kinds[0], 'confirmed')), 'Solid: confirmed by two sources'),
        entry(sample((ctx) => drawEventMark(ctx, 11, 9, kinds[0], 'single')), 'Outline: seen by one source'),
        entry(sample((ctx) => drawEventMark(ctx, 11, 9, kinds[0], 'inferred')), 'Gray dotted: not seen, worked out'),
        !events().every(counts) && entry(sample((ctx) => drawEventMark(ctx, 11, 9, kinds[0], 'single', false)),
          'Gray, struck through: not counted in the score'),
        entry(sample((ctx, w) => {
          ctx.globalAlpha = 0.28;
          ctx.fillStyle = cssColor((KINDS[kinds[0]] ?? KINDS.other).color);
          ctx.fillRect(1, 6, w - 2, 6);
        }), 'Bar: when it could have happened'),
        entry(h('span', { class: 'legend__text' }, '3!'), 'Number with "!": has a remark'),
      ],
      cycles().length > 0 && [
        h('span', { class: 'legend__title' }, 'Cycles'),
        entry(swatch({ pattern: null, color: '--cycle-b' }), 'One counted item, numbered as scored'),
        entry(sample((ctx, w) => {
          ctx.strokeStyle = cssColor('--line-strong');
          ctx.setLineDash([3, 2]);
          ctx.strokeRect(1.5, 3.5, w - 3, 11);
        }), 'Dashed, with "?": its number may be in the wrong place'),
      ],
      states.size > 0 && display.get().siteLanes && [
        h('span', { class: 'legend__title' }, capitalize(`${siteWord(task().task)}s`)),
        [...stateFills(states)].map(([name, fill]) => entry(swatch(fill), capitalize(name))),
      ],
      h('span', { class: 'legend__title' }, 'Hand tracking'),
      Object.entries(TRACKING_LABELS).map(([label, text]) => entry(swatch(TRACKING[label] ?? null), text)),
      model.curves.length > 0 && [
        h('span', { class: 'legend__title' }, 'Curves'),
        entry(line([], '--series'), 'Measured'),
        entry(line([5, 3], '--series'), 'Dashed: estimated'),
        entry(line([], '--grayed'), 'Gray: unreliable'),
        entry(null, 'A break in the line: not available there'),
        (model.result.curves?.units ?? []).length > 0 && entry(sample((ctx, w) => {
          ctx.fillStyle = cssColor('--track');
          ctx.fillRect(1, 8, w - 2, 3);
        }), 'A movement the measures were taken from'),
        phases().length > 0 && Object.entries(PHASE_LABELS).map(([kind, text]) => entry(swatch(PHASES[kind]), text)),
      ],
      review.marks.length > 0 && [
        h('span', { class: 'legend__title' }, 'Marks'),
        entry(sample((ctx) => drawMark(ctx, 6, 1, 16)), 'A moment you marked'),
        entry(sample((ctx, w) => drawMark(ctx, 3, 1, 16, w - 3)), 'A span you marked'),
      ]);
  }

  function renderList() {
    // The reason an event does not count goes under its name, which already says that it does not; the remarks are about the event itself.
    const column = (title, help) => tip(h('th', { scope: 'col' }, title), help);
    replace(list, items.length > 0 && [
      h('h3', { class: 'timeline__events-title' }, `Events (${items.length})`),
      h('div', { class: 'table-scroll' }, h('table', { class: 'table table--compact' },
        h('thead', null, h('tr', null,
          column('Event', 'Select an event to go to it and read about it.'),
          column('Time', 'The best estimate of when it happened.'),
          column('Could have happened between', 'The event cannot have happened before the first time or after the second.'),
          column('How sure', 'Confirmed: two independent sources agree. Seen by one source. Or worked out from what was seen before and after.'),
          column('Remarks', 'What the software noted about the event itself.'))),
        h('tbody', null, [...items].sort((a, b) => a.event.time - b.event.time).map((item) => h('tr', null,
          h('th', { scope: 'row' }, h('button', { class: 'link', type: 'button', onclick: () => choose(item) }, eventName(item)),
            item.event.evidence.why_not_counted && h('div', { class: 'muted' }, capitalize(item.event.evidence.why_not_counted))),
          h('td', null, formatSeconds(item.event.time)),
          h('td', null, `${formatSeconds(item.event.earliest)} and ${formatSeconds(item.event.latest)}`),
          h('td', null, CONFIDENCE_SHORT[item.event.confidence] ?? item.event.confidence),
          h('td', null, item.event.flags.join('; ')))))))]);
  }

  function renderAll() {
    layout();
    renderPickers();
    renderFilters();
    renderTrial();
    renderZoom();
    renderDetail();
    renderLegend();
    renderList();
    drawBoth();
  }

  // ---- the pointer -----------------------------------------------------------

  /** What is under the pointer: a trial handle, an event, a cycle, a mark, or only a place in time. */
  function targetAt(s, event) {
    const box = s.canvas.getBoundingClientRect();
    const [x, y] = [event.clientX - box.left, event.clientY - box.top];
    const row = s.rows.find((r) => y >= r.top && y <= r.top + r.height);
    const nearest = (among) => among.reduce((best, item) => (!best || Math.abs(s.xOf(item.event.time) - x) < Math.abs(s.xOf(best.event.time) - x) ? item : best), null);
    const found = { x, row: row?.key ?? null };
    if (row?.key === 'trial') {
      const { start, end } = trial();
      const near = (t) => (t === null ? Infinity : Math.abs(s.xOf(t) - x));
      if (Math.min(near(start), near(end)) <= REACH) return { ...found, handle: near(end) <= near(start) ? 'end' : 'start' };
    }
    if (row?.key === 'events' || row?.key === 'allEvents') {
      const item = nearest(row.kind ? items.filter((it) => it.event.kind === row.kind) : items);
      if (item && Math.abs(s.xOf(item.event.time) - x) <= (s.strip ? 3 : REACH)) return { ...found, item };
    }
    if (row?.key === 'cycles') {
      const cycle = cycles().find((c) => x >= s.xOf(c.t0) && x <= s.xOf(c.t1));
      if (cycle) return { ...found, cycle };
    }
    if (row?.key === 'marks') {
      const mark = review.marks.find((m) => x >= s.xOf(m.t) - 3 && x <= (m.t_end != null ? s.xOf(m.t_end) + 3 : s.xOf(m.t) + 12));
      if (mark) return { ...found, mark };
    }
    return found;
  }

  /** The tooltip for a moment: the time, the value of each curve shown, and what is under or next to the pointer. */
  function readout(s, target) {
    const t = s.tOf(target.x);
    const lines = [h('strong', null, formatSeconds(t))];
    if (target.item) {
      lines.push(h('div', null, eventTitleText(target.item)), h('div', null, eventTime(target.item.event)));
    } else if (target.cycle) {
      const { cycle } = target;
      lines.push(h('div', null, `${eventLabel(cycle.kind)} ${cycle.n}: ${cycle.open ? `ends at ${formatSeconds(cycle.t1)}; its start is not known`
        : `${formatSeconds(cycle.t0)} to ${formatSeconds(cycle.t1)} (${formatSeconds(cycle.t1 - cycle.t0)})`}`),
      cycle.uncertain && h('div', null, UNCERTAIN_CYCLE));
    } else if (target.mark) {
      const { mark } = target;
      lines.push(h('div', null, `Mark at ${formatSeconds(mark.t)}${mark.t_end != null ? ` to ${formatSeconds(mark.t_end)}` : ''}`
        + (markText(mark) ? `: ${markText(mark)}` : '')));
    }
    if (!s.strip) {
      for (const { curve, color } of plotted) {
        const value = valueAt(curve, t);
        lines.push(h('div', { class: 'timeline__reading' },
          h('span', { class: 'timeline__swatch', style: `background: var(${color})` }),
          `${curve.label}: `, Number.isNaN(value) ? 'not available'
            : `${curve.status === 'estimated' ? '≈ ' : ''}${curveNumber(value)} ${curve.unit}${curve.status === 'unreliable' ? ' (unreliable)' : ''}`));
      }
      // The event nearest in time, when the pointer is not on one.
      if (!target.item && items.length > 0) {
        const near = items.filter((item) => !display.get().hiddenEventKinds.includes(item.event.kind))
          .reduce((best, item) => (!best || Math.abs(item.event.time - t) < Math.abs(best.event.time - t) ? item : best), null);
        if (near) lines.push(h('div', { class: 'timeline__near' }, `Nearest event: ${eventName(near)} at ${formatSeconds(near.event.time)}`));
      }
    }
    return lines;
  }

  function showTooltip(s, content, x, y) {
    s.tooltip.hidden = false;
    replace(s.tooltip, content);
    const width = s.tooltip.offsetWidth;
    s.tooltip.style.left = `${Math.min(Math.max(0, x + 12), Math.max(0, s.width - width))}px`;
    if (s.strip) {
      // Above the strip, clear of the videos' controls by its own height.
      s.tooltip.style.top = 'auto';
      s.tooltip.style.bottom = `${s.canvas.clientHeight + 6}px`;
    } else {
      // Under the pointer, or above it on the lowest rows, where the tab's pane would cut the box off.
      const height = s.tooltip.offsetHeight;
      const below = y + 18;
      s.tooltip.style.top = `${below + height <= s.canvas.clientHeight ? below : Math.max(0, y - 12 - height)}px`;
    }
  }

  function hideTooltips() {
    strip.tooltip.hidden = true;
    full.tooltip.hidden = true;
    cursor.hidden = true;
  }

  function startHandle(edge) {
    dragging = { edge, value: trial()[edge], moved: false };
  }

  function moveHandle(s, t) {
    const stored = trialWindow(model, review);
    // The start cannot pass the end, nor the end the start.
    dragging.value = dragging.edge === 'start'
      ? Math.min(t, (stored.end ?? model.duration) - MIN_TRIAL_S)
      : Math.max(t, (stored.start ?? 0) + MIN_TRIAL_S);
    dragging.moved = true;
    const row = s.rows.find((r) => r.key === 'trial');
    showTooltip(s, `${capitalize(dragging.edge)} of the timed trial: ${formatSeconds(dragging.value)}`, s.xOf(dragging.value) - 12, row.top + row.height - 12);
    drawBoth();
  }

  function attach(s) {
    const { canvas } = s;
    const local = (event) => event.clientX - canvas.getBoundingClientRect().left;

    canvas.addEventListener('pointerdown', (event) => {
      if (event.button !== 0) return;
      const target = targetAt(s, event);
      canvas.setPointerCapture(event.pointerId);
      hideTooltips();
      if (target.handle) {
        startHandle(target.handle);
      } else if (target.row === 'window') {
        const t = s.tOf(target.x);
        const near = (edge) => view && Math.abs(s.xOf(edge) - target.x) <= REACH;
        const mode = near(view?.t0) ? 'from' : near(view?.t1) ? 'to' : view && t > view.t0 && t < view.t1 ? 'pan' : 'new';
        choosing = { mode, x: target.x, t, now: t, t0: view?.t0, t1: view?.t1, moved: false };
      } else if (target.item) {
        choose(target.item);
      } else if (target.cycle) {
        onPause();
        onSeek(target.cycle.t0);
      } else if (target.mark) {
        onPause();
        onSeek(target.mark.t);
      } else {
        scrubbing = true;
        onScrub(true);
        onSeek(s.tOf(target.x));
      }
    });

    canvas.addEventListener('pointermove', (event) => {
      const x = local(event);
      const t = s.tOf(x);
      if (dragging) {
        moveHandle(s, t);
      } else if (choosing) {
        choosing.moved ||= Math.abs(x - choosing.x) > CLICK_PX;
        choosing.now = t;
        if (!choosing.moved) return;
        if (choosing.mode === 'pan') setView(choosing.t0 + (t - choosing.t), choosing.t1 + (t - choosing.t));
        else if (choosing.mode === 'from') setView(Math.min(t, choosing.t1 - MIN_VIEW_S), choosing.t1);
        else if (choosing.mode === 'to') setView(choosing.t0, Math.max(t, choosing.t0 + MIN_VIEW_S));
        else drawBoth();
      } else if (scrubbing) {
        onSeek(t);
      } else {
        const target = targetAt(s, event);
        canvas.style.cursor = target.handle ? 'ew-resize' : target.item || target.mark || target.cycle ? 'pointer'
          : target.row === 'window' ? 'col-resize' : 'default';
        if (s.strip && target.row === 'window') {
          showTooltip(s, [h('strong', null, formatSeconds(t)),
            h('div', null, view ? 'Drag to move or resize the part shown on the Timeline tab. Double-click for the whole recording.'
              : 'Drag along this lane to zoom the Timeline tab in on a part of the recording.')], x, 0);
        } else {
          showTooltip(s, readout(s, target), x, event.clientY - canvas.getBoundingClientRect().top);
        }
        if (!s.strip) {
          cursor.hidden = false;
          cursor.style.transform = `translateX(${x}px)`;
        }
      }
    });

    const release = () => {
      if (dragging) {
        // A handle that was only pressed, not moved, stays as the software set it.
        const patch = dragging.moved ? { [`trial_${dragging.edge}_s`]: Math.round(dragging.value * 1000) / 1000 } : null;
        dragging = null;
        hideTooltips();
        if (patch) onTrial(patch);
        else drawBoth();
      }
      if (choosing) {
        const { mode, moved, t, now } = choosing;
        choosing = null;
        if (mode === 'new' && moved) setView(Math.min(t, now), Math.max(t, now));
        // A click in the lane goes to that moment, as anywhere else on the strip.
        else if (!moved) onSeek(t);
        drawBoth();
      }
      if (scrubbing) {
        scrubbing = false;
        onScrub(false);
      }
    };
    canvas.addEventListener('pointerup', release);
    canvas.addEventListener('pointercancel', release);
    canvas.addEventListener('pointerleave', () => { if (!dragging) hideTooltips(); });
    canvas.addEventListener('wheel', (event) => {
      const factor = wheelZoom(event);
      if (factor !== null) {
        zoomAt(factor, s.tOf(event.offsetX));
      } else if (view && (event.shiftKey || Math.abs(event.deltaX) > Math.abs(event.deltaY))) {
        // Sideways scrolling moves along the recording once it is zoomed in.
        event.preventDefault();
        const shift = ((event.deltaX || event.deltaY) / full.plot()) * (view.t1 - view.t0);
        setView(view.t0 + shift, view.t1 + shift);
      }
    }, { passive: false });
    if (s.strip) {
      canvas.addEventListener('dblclick', (event) => {
        if (targetAt(s, event).row === 'window') setView(0, model.duration);
      });
    }
    return onResize(canvas, () => draw(s));
  }

  const stopWatching = [attach(strip), attach(full)];
  // A display preference changed (a kind of event hidden, a curve chosen). The chips
  // are left as they are: one of them has the focus.
  const stopListening = display.subscribe(() => {
    if (!model) return;
    const before = plotted.map(({ curve }) => curve.key).join();
    layout();
    // The lists of curves are rebuilt only when the choice changed: each offers what the other has not taken.
    if (before !== plotted.map(({ curve }) => curve.key).join()) {
      const focused = pickers.contains(document.activeElement) ? [...pickers.querySelectorAll('select')].indexOf(document.activeElement) : -1;
      renderPickers();
      renderFilters();
      pickers.querySelectorAll('select')[focused]?.focus();
    }
    renderLegend();
    drawBoth();
  });

  return {
    strip: stripElement,
    element,
    legend,
    /**
     * Show a recording, or the same recording after a new analysis or a change of the review.
     * @param {RecordingModel} nextModel
     * @param {Review} nextReview
     */
    setData(nextModel, nextReview) {
      model = nextModel;
      review = nextReview;
      if (view && view.t1 > model.duration) view = null;
      stripCanvas.setAttribute('aria-valuemax', model.duration.toFixed(2));
      renderAll();
    },
    /** @param {number} t */
    setTime(t) {
      time = t;
      // The part shown follows a playhead that plays or steps out of it.
      if (view && !choosing && !scrubbing && (t < view.t0 || t > view.t1)) {
        const span = view.t1 - view.t0;
        setView(t - 0.1 * span, t + 0.9 * span);
        return;
      }
      placePlayhead(strip);
      placePlayhead(full);
    },
    /** Draw a curve on the timeline, in place of the first one. @param {string} key */
    plot(key) {
      if (!model.curves.some((curve) => curve.key === key)) return;
      display.set({ curves: [key, ...display.get().curves.slice(1).filter((other) => other !== key)] });
    },
    /** Show a message about the timed trial under the rows, such as why an end could not be set. */
    report(text, failed = false) {
      problem.textContent = text;
      problem.classList.toggle('confirmation--failed', failed);
    },
    /** Redraw after the timeline becomes visible: a hidden canvas has no size. */
    redraw: drawBoth,
    /** Lay out the rows again for the tab's current size, and redraw. */
    fit() {
      if (!model) return;
      layout();
      drawBoth();
    },
    destroy() {
      for (const stop of stopWatching) stop();
      stopListening();
    },
  };
}
