/**
 * The overview of a patient: one row per test and hand, one column per visit day,
 * and in each cell the score of every recording made that day, with its status.
 *
 * The grid is also where the scope is chosen: a click on a score puts that
 * recording in scope or takes it out, a click on a row's or a day's name does so
 * for all of its recordings, and a double click or Enter opens the recording.
 */

import { h } from '../dom.js';
import { dayKey, formatClock, formatDate, formatLongDate, formatNumber, handLabel, naturalCompare, testName, valueText } from '../format.js';
import { link } from '../router.js';
import { tip, tipLines } from '../tip.js';
import { isWorse } from '../trust.js';
import { analysisState, scoreOf, selectable, testAndHand, testOf } from './rows.js';

/** @typedef {import('../types.js').RecordingRow} RecordingRow */

const MARKS = { estimated: '≈', unreliable: '!' };
/** How many reasons a tip lists before it points to the recording for the rest. */
const REASONS_SHOWN = 3;

const status = (score) => (score.value === null ? 'unavailable' : score.status);

/** A cell's hover help about its recording. */
function cellTip(patient, row, score) {
  const state = analysisState(patient, row);
  const reasons = status(score) === 'measured' ? [] : score.reasons;
  return tipLines(
    `${formatLongDate(row.started_at)}, ${formatClock(row.started_at)}`,
    testAndHand(testOf(row), row.hand),
    state || `${row.outcome?.label ?? 'Score'}: ${valueText(score)}${status(score) === 'measured' || status(score) === 'unreliable' ? '' : `, ${status(score) === 'unavailable' ? 'not available' : status(score)}`}`,
    reasons.slice(0, REASONS_SHOWN),
    reasons.length > REASONS_SHOWN && `${reasons.length - REASONS_SHOWN} more in the recording.`,
    !state && row.quality && isWorse(row.quality, status(score)) && `A check that bears on the score came out ${row.quality === 'unavailable' ? 'not available' : row.quality}.`,
    row.excluded && 'Left out of comparisons.',
    state ? 'Double-click or press Enter to open it.' : 'Click to put it in scope or take it out. Double-click or press Enter to open it.');
}

/**
 * @param {object} options
 * @param {string} options.patient
 * @param {RecordingRow[]} options.rows  In time order.
 * @param {Set<string>} options.selected  The recordings chosen; read each time the grid is drawn or updated.
 * @param {Set<string>} [options.lit]  Recordings an answer pointed at, which are marked.
 * @param {(ids: string[], on: boolean) => void} options.onSelect  Put recordings in scope or take them out.
 * @returns {{element: HTMLElement, update: () => void}}  `update` shows the selection as it is now.
 */
export function overviewGrid({ patient, rows, selected, lit = new Set(), onSelect }) {
  const days = [...new Set(rows.map((row) => dayKey(row.started_at)))].sort((a, b) => (!a || !b ? (a ? -1 : 1) : a.localeCompare(b)));
  const series = [...new Map(rows.map((row) => [`${testOf(row) ?? ''}\n${row.hand ?? ''}`, { test: testOf(row), hand: row.hand }])).entries()]
    .sort(([, a], [, b]) => naturalCompare(a.test ?? '￿', b.test ?? '￿') || naturalCompare(a.hand ?? '', b.hand ?? ''));
  const cells = new Map();
  const groups = [];

  const open = (row) => { location.hash = link.recording(patient, row.id); };

  function cell(row) {
    const score = scoreOf(row);
    const state = analysisState(patient, row);
    const can = selectable(patient, row);
    const shown = status(score);
    const button = h('button', {
      class: `visits__cell visits__cell--${state ? 'pending' : shown}${row.excluded ? ' visits__cell--left-out' : ''}${lit.has(row.id) ? ' visits__cell--lit' : ''}`,
      type: 'button',
      'aria-pressed': 'false',
      'aria-disabled': can ? null : 'true',
      'aria-label': `${formatDate(row.started_at)} ${formatClock(row.started_at)}, ${state || valueText(score)}`,
      onclick: () => { if (can || selected.has(row.id)) onSelect([row.id], !selected.has(row.id)); },
      ondblclick: () => open(row),
      onkeydown: (event) => {
        if (event.key !== 'Enter') return;
        event.preventDefault();
        open(row);
      },
    }, state ? h('span', { class: 'visits__state' }, state)
      : [MARKS[shown] && h('span', { class: 'visits__mark', 'aria-hidden': 'true' }, MARKS[shown]),
        h('span', { class: 'visits__number' }, shown === 'unavailable' ? '—' : formatNumber(score.value))]);
    cells.set(row.id, button);
    return tip(button, () => cellTip(patient, row, score));
  }

  /** A row's or a day's name: one press puts all of its recordings in scope, or takes them out when all are in. */
  function groupButton(text, members, says) {
    const usable = members.filter((row) => selectable(patient, row));
    if (usable.length === 0) return h('span', null, text);
    const button = tip(h('button', { class: 'visits__group', type: 'button', 'aria-pressed': 'false',
      onclick: () => onSelect(usable.map((row) => row.id), !usable.every((row) => selected.has(row.id))) }, text), says);
    groups.push([button, usable]);
    return button;
  }

  const table = h('table', { class: 'table visits' },
    h('thead', null, h('tr', null,
      h('th', { scope: 'col' }, 'Test and hand'),
      days.map((day) => {
        const members = rows.filter((row) => dayKey(row.started_at) === day);
        return h('th', { scope: 'col' }, groupButton(day ? formatDate(members[0].started_at) : 'Date not known', members,
          'Put every recording of this day in scope, or take them out.'));
      }))),
    h('tbody', null, series.map(([, { test, hand }]) => {
      const members = rows.filter((row) => testOf(row) === test && row.hand === hand);
      const scored = members.find((row) => row.outcome);
      return h('tr', null,
        h('th', { scope: 'row' },
          groupButton(test ? testName(test) : 'Test not recognized', members, 'Put every recording of this test and hand in scope, or take them out.'),
          h('div', { class: 'visits__about' }, handLabel(hand),
            scored && ` · ${scored.outcome.label}${scored.outcome.unit ? ` (${scored.outcome.unit})` : ''}`)),
        days.map((day) => h('td', null, h('div', { class: 'visits__cells' },
          members.filter((row) => dayKey(row.started_at) === day).map(cell)))));
    })));

  function update() {
    for (const [id, button] of cells) button.setAttribute('aria-pressed', String(selected.has(id)));
    for (const [button, members] of groups) button.setAttribute('aria-pressed', String(members.every((row) => selected.has(row.id))));
  }
  update();
  return { element: h('div', { class: 'table-scroll visits__scroll' }, table), update };
}
