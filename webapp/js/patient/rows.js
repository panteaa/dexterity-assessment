/**
 * How the rows of a patient's recording list are read, shared by every tab of the
 * patient page.
 */

import { jobOf } from '../jobs.js';
import { dayKey, formatClock, formatDate, handLabel, plural, testName } from '../format.js';

/** @typedef {import('../types.js').RecordingRow} RecordingRow */

/** The test a row belongs to: what the analysis found, else what the folder is called. */
export function testOf(row) {
  return row.task ?? row.task_hint;
}

/** Whether the server holds a result for this recording, possibly from an analysis that is out of date by now. */
export function hasResult(row) {
  return row.quality !== null;
}

/**
 * Whether a recording can go into the scope: the server compares and reports only
 * a recording whose analysis is complete and up to date, built from the corrections
 * as they are now, and not one that has been queued to be analyzed again since the
 * list was loaded.
 */
export function selectable(patient, row) {
  return row.state === 'ready' && !row.older_than_review && hasResult(row) && !jobOf(patient, row.id);
}

export function needsAnalysis(row) {
  return ['waiting', 'outdated', 'failed'].includes(row.state) || (row.state === 'ready' && row.older_than_review);
}

/**
 * The score of a recording whose analysis is complete, up to date and built from
 * the corrections as they are now; "not available", with the reason, when that
 * analysis gave none. Any other recording has no score: what an earlier analysis
 * found may no longer hold.
 */
export function scoreOf(row) {
  const none = (...reasons) => ({ value: null, unit: '', status: 'unavailable', reasons });
  if (row.state !== 'ready' || row.older_than_review) return none();
  return row.outcome ?? none(row.task ? 'The analysis gave no score.' : 'No test was recognized in the recording.');
}

/** The state of the analysis, in a few words, for a recording that has no score to show. */
export function analysisState(patient, row) {
  const job = jobOf(patient, row.id);
  if (job?.state === 'running' || row.state === 'running') return 'Being analyzed';
  if (job?.state === 'queued') return 'Waiting for its turn';
  if (row.state === 'ready' && row.older_than_review) return 'Computed before the latest corrections';
  if (row.state === 'failed') return 'Analysis failed';
  if (row.state === 'outdated') return 'Out of date';
  if (row.state === 'ready') return '';
  return hasResult(row) ? 'Analysis not complete' : 'Not analyzed yet';
}

/** "Nine-Hole Peg Test, right hand". */
export function testAndHand(test, hand) {
  return `${test ? testName(test) : 'Test not recognized'}, ${handLabel(hand).toLowerCase()}`;
}

/**
 * The recordings shown when none is selected: every one that can be compared of the
 * test and hand recorded last, the most recent fifty at most (what the server takes
 * in one request).
 * @param {string} patient
 * @param {RecordingRow[]} rows  In time order.
 * @returns {RecordingRow[]}
 */
export function latestSeries(patient, rows) {
  const usable = rows.filter((row) => selectable(patient, row) && row.task);
  const last = usable[usable.length - 1];
  return last ? usable.filter((row) => row.task === last.task && row.hand === last.hand).slice(-50) : [];
}

/**
 * The recordings in scope as one line: which test and hand, how many, and when.
 * @param {RecordingRow[]} rows  In time order.
 */
export function describe(rows) {
  if (rows.length === 0) return '';
  const kinds = [...new Set(rows.map((row) => testAndHand(testOf(row), row.hand)))];
  const days = [...new Set(rows.map((row) => dayKey(row.started_at)))];
  const first = rows[0].started_at;
  const last = rows[rows.length - 1].started_at;
  const when = rows.length === 1 ? `${formatDate(first)}, ${formatClock(first)}`
    : days.length === 1 ? formatDate(first) : `${formatDate(first)} to ${formatDate(last)}`;
  const what = kinds.length === 1 ? kinds[0] : `${kinds.length} tests or hands`;
  return `${what} · ${plural(rows.length, 'recording')} · ${when}`;
}
