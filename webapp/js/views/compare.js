/**
 * Recordings side by side: the Compare tab of the patient page.
 *
 * Only recordings of the same test, done with the same hand and scored the same
 * way, are compared, in the order they were made. The server chooses the value in
 * each row that the others are compared with and computes each change. A change is written in
 * the measure's own unit and in percent, with no word or color for better or worse:
 * for the movement measures that depends on the patient and on the aim of the
 * therapy. Only the score, taken by the software or by the clinician, has an agreed
 * direction, and the table says which.
 *
 * The table shows the score and the measures chosen for the test; what a measure
 * means, and what its value is based on in each recording, is in the tip on its name.
 */

import { onResize } from '../canvas.js';
import { rowChart } from '../chart.js';
import { h, notice, oneLine, replace } from '../dom.js';
import { formatChange, formatDateTime, lowerFirst, trialEnding } from '../format.js';
import { dashboard } from '../patient/address.js';
import { ABOUT_THE_RECORDINGS, chosenFor, choosable, hasValues, measurePicker } from '../patient/measures.js';
import { testAndHand } from '../patient/rows.js';
import { link } from '../router.js';
import { term, tip, tipLines } from '../tip.js';
import { isWorse, statusNode, valueNode } from '../trust.js';

/** @typedef {import('../types.js').CompareGroup} CompareGroup */
/** @typedef {import('../types.js').CompareRow} CompareRow */

const MISSING = { value: null, unit: '', status: 'unavailable', reasons: ['This recording has no such value.'] };

const STARTING_POINT = 'The earliest recording with a usable value. The changes of the other recordings are counted from it, and stated without judgment.';

/**
 * The reasons shared by every value of a row, which are shown once for the row
 * instead of in each cell. None when fewer than two recordings have the value.
 * @param {(import('../types.js').Value|null)[]} values
 * @returns {string[]}
 */
function sharedReasons(values) {
  const present = values.filter((value) => value !== null);
  if (present.length < 2) return [];
  const reasonsOf = (value) => (value.value !== null && value.status === 'measured' ? [] : value.reasons);
  return reasonsOf(present[0]).filter((reason) => present.every((value) => reasonsOf(value).includes(reason)));
}

/**
 * @param {string} patient
 * @param {CompareGroup} group
 * @param {boolean} named  Another group holds the same test and hand scored another way, so the heading names the score.
 * @param {Set<string>} lit  Measures an answer or a report pointed at: shown whatever is chosen, and marked.
 */
function groupSection(patient, group, named, lit) {
  const single = group.recordings.length === 1;
  const columns = group.recordings.length + 2;
  const leftOut = (i) => group.recordings[i].excluded;
  // The score, the clinician's own score and the total with penalties have the same
  // direction; it is stated once, on the first of them.
  const directed = group.rows.find((row) => row.better);

  /**
   * What a measure means, then what its value is based on in each recording that
   * reports it, under that recording's date as in the column headings.
   * @param {CompareRow} row
   */
  const about = (row) => tipLines(row.definition,
    (row.details ?? []).map((detail, i) => detail && `${formatDateTime(group.recordings[i].started_at)}: ${detail}`));

  /** @param {CompareRow} row */
  const measureRow = (row) => {
    const { base } = row;
    const shared = sharedReasons(row.values);
    const own = (value) => ({ ...value, reasons: value.reasons.filter((reason) => !shared.includes(reason)) });
    /** The line under a value: its change, or why a value with a number has none. */
    const under = (value, i) => {
      if (i === base) return term('starting point', STARTING_POINT);
      if (row.change[i]) return formatChange(row.change[i], row.unit);
      // A missing value already says so, and so does a recording that was left out.
      if (value === null || value.value === null || leftOut(i)) return null;
      // Only measured and estimated values are compared, and of those only values taken
      // from the same point of the hand as the starting point; the notes at the top say why.
      const usable = value.status === 'measured' || value.status === 'estimated';
      return usable && row.points && row.points[i] !== row.points[base] ? 'from another point of the hand' : 'not compared';
    };
    const name = row.unit ? `${row.label} (${row.unit})` : row.label;
    return h('tr', { class: lit.has(row.key) ? 'compare__row--lit' : null, dataset: { measure: row.key } },
      h('th', { scope: 'row' },
        row.definition ? term(name, about(row), 'div') : h('div', null, name),
        row.better && (row === directed || row.better !== directed.better)
          && h('div', { class: 'muted' }, `A ${row.better} value is the better performance.`),
        !single && base === null && h('div', { class: 'muted' }, 'No usable value to compare.'),
        shared.map((reason) => h('div', { class: 'muted' }, oneLine(reason)))),
      row.values.map((value, i) => h('td', null,
        valueNode(value ? own(value) : MISSING),
        !single && base !== null && h('div', { class: 'compare__change' }, under(value, i)))),
      h('td', null, rowChart(row.values)));
  };
  const rowGroup = (name, rows) => rows.length > 0 && [
    h('tr', { class: 'compare__heading' }, h('th', { colspan: columns, scope: 'rowgroup' }, name)),
    rows.map(measureRow),
  ];

  // The server puts the test's own score first.
  const [score, ...others] = group.rows;
  // A measure that no recording has a value for gets no row of dashes: those are
  // named together in one closing line.
  const absent = others.filter((row) => !hasValues(row));
  const scoreStatus = (i) => (score.values[i] && score.values[i].value !== null ? score.values[i].status : 'unavailable');
  const body = h('tbody');

  let fill = (chosen) => {
    const shown = choosable(group).filter((row) => chosen.has(row.key) || lit.has(row.key));
    // The scores come first, then the measures under the server's headings. Counts
    // that describe the recordings or the evidence are kept apart from those that
    // describe the patient, under their own heading.
    const scores = shown.filter((row) => row.better);
    const ofPatient = shown.filter((row) => !row.better && !row.diagnostic);
    const ofRecordings = shown.filter((row) => row.diagnostic);
    replace(body, measureRow(score), scores.map(measureRow),
      [...new Set(ofPatient.map((row) => row.group))].map((name) => rowGroup(name, ofPatient.filter((row) => row.group === name))),
      rowGroup(ABOUT_THE_RECORDINGS, ofRecordings));
  };
  // With many recordings the columns are wider than the page. Before the table scrolls sideways it switches to a compact
  // layout: the mark replaces the status word and the dates take two lines, so that the chart at the end stays in view.
  const scroll = h('div', { class: 'table-scroll compare__scroll' });
  function fit() {
    scroll.classList.remove('compare__scroll--dense');
    scroll.classList.toggle('compare__scroll--dense', scroll.scrollWidth > scroll.clientWidth + 1);
  }
  const whole = fill;
  fill = (chosen) => {
    whole(chosen);
    fit();
  };
  fill(chosenFor('compare', group));
  // Measured in the next frame: the compact layout changes the table's height, and Safari reports a resize made
  // inside the observer as an error on the page.
  onResize(scroll, () => requestAnimationFrame(fit));

  return h('section', { class: 'card compare__group' },
    h('div', { class: 'compare__head' },
      h('h2', null, testAndHand(group.task, group.hand) + (named && group.outcome_label ? `, ${lowerFirst(group.outcome_label)}` : '')),
      choosable(group).length > 0 && measurePicker({ tab: 'compare', group, onChange: fill })),
    single && h('p', { class: 'banner' }, `Only one recording ${named ? 'scored this way' : 'of this test and hand'} is in scope, `
      + 'so there is nothing to compare it with.'),
    replace(scroll, h('table', { class: 'table compare__table' },
      h('thead', null, h('tr', null,
        h('th', { scope: 'col' }, 'Measure'),
        group.recordings.map((recording, i) => h('th', { scope: 'col' },
          h('a', { href: link.recording(patient, recording.id) }, formatDateTime(recording.started_at)),
          // As in the patient's list: a completed test is not labeled as such.
          recording.trial_status && recording.trial_status !== 'completed'
            && h('div', { class: 'compare__about' }, trialEnding(recording.trial_status)),
          // As in the patient's list: only when a check that affects the score has a worse status than the score.
          recording.quality && isWorse(recording.quality, scoreStatus(i))
            && h('a', { class: 'checks-pointer', href: link.checks(patient, recording.id) }, 'Checks: ', statusNode(recording.quality)),
          recording.excluded && h('div', { class: 'tag' }, 'Left out of comparisons'))),
        tip(h('th', { scope: 'col' }, 'In time order'), 'The values of the row as a small chart, oldest first, on a scale that starts at zero.'))),
      body)),
    absent.length > 0 && h('p', { class: 'muted compare__absent' },
      `Not available in ${single ? 'this recording' : 'any of these recordings'}: ${absent.map((row) => row.label).join(', ')}.`),
    group.measurement_error_note && h('p', { class: 'compare__note' }, group.measurement_error_note));
}

/**
 * The comparison as the Compare tab shows it.
 * @param {object} options
 * @param {string} options.patient
 * @param {CompareGroup[]} options.groups
 * @param {string[]} options.notes  The server's remarks on the selection as a whole.
 * @param {Set<string>} options.lit  Measures an answer or a report pointed at.
 * @returns {HTMLElement}
 */
export function compareTab({ patient, groups, notes, lit }) {
  return h('div', { class: 'compare' },
    h('p', { class: 'print-only print-title' }, `Dexterity test results: ${patient}`),
    notes.map((text) => h('p', { class: 'banner' }, text)),
    groups.length === 0 && notice('Nothing to compare', 'None of the recordings in scope has a recognized test.'),
    groups.map((group) => groupSection(patient, group,
      groups.some((other) => other !== group && other.task === group.task && other.hand === group.hand), lit)));
}

/**
 * The old compare address, #/patient/<id>/compare?ids=a,b, redirects to
 * the Compare tab with the same recordings in scope.
 * @param {HTMLElement} container
 * @param {import('../router.js').Route} route
 */
export function mount(container, route) {
  location.replace(dashboard(route.patient, { tab: 'compare', ids: route.ids }));
}
