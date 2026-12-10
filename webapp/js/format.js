/**
 * Turning data into the words and numbers a clinician reads.
 *
 * Nothing here decides anything about a result; it only writes dates, times,
 * numbers and the server's short codes in plain language.
 */

/** @typedef {import('./types.js').Value} Value */

const MINUS = '\u2212';
const NO_BREAK = '\u00a0';

export const TEST_NAMES = {
  '9HPT': 'Nine-Hole Peg Test',
  BBT: 'Box and Blocks Test',
  FDT: 'Functional Dexterity Test',
};

/** Full name of a test, or the code itself for one this app does not know. */
export function testName(task) {
  return TEST_NAMES[task] ?? task;
}

/** What one place on the equipment is called for each test. */
const SITE_WORDS = { '9HPT': 'hole', FDT: 'peg place', BBT: 'compartment' };

export function siteWord(task) {
  return SITE_WORDS[task] ?? 'place';
}

/**
 * The number a person reads for a hole, peg place or compartment. The server
 * numbers them from 0 (an event's `site`, the keys of `site_states`); people count
 * from 1, and so do the sentences the server writes.
 * @param {number|string} site
 */
export function siteNumber(site) {
  return Number(site) + 1;
}

/** The analysis steps in the order they run, in the words shown to the clinician. */
export const STEP_LABELS = {
  video: 'Preparing the videos',
  hands: 'Finding the hands in each video',
  calibration: 'Relating the two cameras',
  skeleton: 'Following the hand through the recording',
  task: 'Reading the test',
  measures: 'Computing the measures',
};

/**
 * What a running analysis is doing: its step in words, with the progress of the
 * step where the step reports it. An analysis is listed as running an instant
 * before its first step is named.
 * @param {{step: string, progress: number}} job
 */
export function stepProgress(job) {
  const label = STEP_LABELS[job.step] ?? 'Starting';
  return job.progress > 0 ? `${label}, ${Math.round(100 * job.progress)}%` : label;
}

const EVENT_LABELS = {
  insert: 'Peg put in',
  remove: 'Peg taken out',
  lift: 'Peg lifted',
  turn: 'Peg turned',
  replace: 'Peg put back unturned',
  transfer: 'Block moved',
};

export function eventLabel(kind) {
  return EVENT_LABELS[kind] ?? capitalize(kind);
}

const TRIAL_ENDINGS = {
  completed: 'Test completed',
  'stopped early': 'Stopped early',
  'recording ended': 'Recording ended before the test did',
  'not found': 'No attempt at the test was found',
};

/** How the test ended, in words; the server's own word for a status this app does not know. */
export function trialEnding(status) {
  return TRIAL_ENDINGS[status] ?? capitalize(status);
}

export function handLabel(side) {
  if (side === 'left') return 'Left hand';
  if (side === 'right') return 'Right hand';
  return 'Hand not known';
}

export function capitalize(text) {
  return text.charAt(0).toUpperCase() + text.slice(1);
}

/** A name as it reads inside a sentence: "Camera 900000000002" becomes "camera 900000000002". */
export function lowerFirst(text) {
  return text.charAt(0).toLowerCase() + text.slice(1);
}

/** "1 recording", "3 recordings". */
export function plural(count, one, many = `${one}s`) {
  return `${count} ${count === 1 ? one : many}`;
}

const collator = new Intl.Collator(undefined, { numeric: true, sensitivity: 'base' });

/** Order names so that P2 comes before P10. */
export function naturalCompare(a, b) {
  return collator.compare(a, b);
}

/**
 * Read the server's local wall-clock time ("2026-11-24T12:35:04.933948").
 * Parsed by hand because browsers disagree on fractions longer than milliseconds.
 * @param {string|null} iso
 * @returns {Date|null}
 */
function parseLocal(iso) {
  const m = /^(\d{4})-(\d\d)-(\d\d)T(\d\d):(\d\d)(?::(\d\d))?/.exec(iso ?? '');
  return m ? new Date(+m[1], +m[2] - 1, +m[3], +m[4], +m[5], +(m[6] ?? 0)) : null;
}

/** The calendar day of a server time, for grouping; empty when the time is unknown. */
export function dayKey(iso) {
  return (iso ?? '').slice(0, 10);
}

const DATE = new Intl.DateTimeFormat(undefined, { day: 'numeric', month: 'short', year: 'numeric' });
const LONG_DATE = new Intl.DateTimeFormat(undefined, { weekday: 'long', day: 'numeric', month: 'long', year: 'numeric' });
const CLOCK = new Intl.DateTimeFormat(undefined, { hour: 'numeric', minute: '2-digit' });

export function formatDate(iso) {
  const date = parseLocal(iso);
  return date ? DATE.format(date) : 'Date not known';
}

export function formatLongDate(iso) {
  const date = parseLocal(iso);
  return date ? LONG_DATE.format(date) : 'Date not known';
}

export function formatClock(iso) {
  const date = parseLocal(iso);
  return date ? CLOCK.format(date) : 'Time not known';
}

export function formatDateTime(iso) {
  return parseLocal(iso) ? `${formatDate(iso)}, ${formatClock(iso)}` : 'Date not known';
}

const MONTHS = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'];

/**
 * A date as the server writes dates in a note: "Nov 24, 2026". A note is in
 * English whatever language the computer is set to, and its own dates must read
 * like the ones in its sentences.
 */
export function formatNoteDate(iso) {
  const date = parseLocal(iso);
  return date ? `${MONTHS[date.getMonth()]} ${date.getDate()}, ${date.getFullYear()}` : 'date not known';
}

/** A date and time as the server writes them in a note, on the 12-hour clock: "Nov 24, 2026, 12:35 PM". */
export function formatNoteTime(iso) {
  const date = parseLocal(iso);
  if (!date) return 'date not known';
  const hours = date.getHours();
  return `${formatNoteDate(iso)}, ${hours % 12 || 12}:${String(date.getMinutes()).padStart(2, '0')} ${hours < 12 ? 'AM' : 'PM'}`;
}

/** The time of day right now, for "saved at" confirmations. */
export function clockNow() {
  return CLOCK.format(new Date());
}

/**
 * A number as the server computed it, without digits it does not have: at most
 * three decimals, no trailing zeros, a real minus sign.
 */
export function formatNumber(number) {
  return String(Math.round(number * 1000) / 1000).replace('-', MINUS);
}

/**
 * The unit as it reads after a number: exactly one of something loses its plural s
 * ("1 peg", "1 time"), by the rule the server's sentences follow.
 */
export function unitFor(number, unit) {
  return Math.abs(number) === 1 && /^[a-z]{2,}s$/i.test(unit) ? unit.slice(0, -1) : unit;
}

/** A number with its unit, kept together on one line. */
export function withUnit(text, unit) {
  if (!unit) return text;
  return unit === '%' ? `${text}%` : `${text}${NO_BREAK}${unit}`;
}

/** A moment or a length of time on the recording timeline: "12.43 s". */
export function formatSeconds(seconds, decimals = 2) {
  return withUnit(seconds.toFixed(decimals).replace('-', MINUS), 's');
}

/**
 * A value as one line of text, with the same marks the page uses, for places that
 * cannot hold markup: chart labels, copied notes, descriptions for screen readers.
 * @param {Value} value
 */
export function valueText(value) {
  if (value.value === null || value.status === 'unavailable') return '—';
  const text = withUnit(formatNumber(value.value), unitFor(value.value, value.unit));
  if (value.status === 'estimated') return `≈${NO_BREAK}${text}`;
  if (value.status === 'unreliable') return `${text} (unreliable)`;
  return text;
}

function signed(number) {
  const sign = number > 0 ? '+' : number < 0 ? MINUS : '';
  return sign + formatNumber(Math.abs(number));
}

/**
 * A change between two recordings, written without judgment: "+3.1 s (+14%)".
 * @param {{absolute: number, percent: number|null}} change
 * @param {string} unit
 */
export function formatChange(change, unit) {
  // A change in a percentage is written in percentage points, so that it is not
  // mistaken for the relative change next to it.
  const absolute = unit === '%' ? `${signed(change.absolute)} percentage points`
    : withUnit(signed(change.absolute), unitFor(change.absolute, unit));
  return change.percent === null ? absolute : `${absolute} (${signed(change.percent)}%)`;
}
