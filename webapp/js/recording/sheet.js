/**
 * The recording on paper: one sheet a clinician can file.
 *
 * Whose results they are, the test and hand, the score with its reasons, what the
 * test counted, the measures, the range of motion in brief, the checks on how far
 * the recording can be trusted, and the clinician's own note and marks. No
 * pictures, no timeline rows and nothing to press. The sheet is kept up to date
 * with the page and is shown only when the page is printed.
 */

import { h, replace } from '../dom.js';
import { formatClock, formatLongDate, formatNumber, trialEnding, unitFor, withUnit } from '../format.js';
import { statusNode, valueNode, worstOf } from '../trust.js';
import { markSpan } from './annotations.js';
import { byLabel, checkTexts, checksOf } from './panels.js';
import { spreadLine, unsaid } from './scorecard.js';
import { markText } from './timeline.js';

/** @typedef {import('./model.js').RecordingModel} RecordingModel */
/** @typedef {import('../types.js').Review} Review */

/**
 * @param {string} patient
 * @returns {{element: HTMLElement, update: (shown: {model: RecordingModel, review: Review, note: string,
 *   test: string, hand: string, trial: string}) => void}}
 *   `test` and `hand` are as the top of the page names them, `trial` is the timeline's sentence about the timed
 *   trial, and `note` is the note currently in its box.
 */
export function createSheet(patient) {
  const element = h('article', { class: 'sheet print-only' });

  return {
    element,
    update({ model, review, note, test, hand, trial }) {
      const { result } = model;
      const { task, quality, rom } = result;
      const started = result.recording.started_at;
      // A reason repeated by a check is left to the check, which the sheet lists in full.
      const asking = (quality?.items ?? []).filter((item) => item.asks);
      const outcome = task?.outcome ?? { value: null, unit: '', status: 'unavailable', reasons: task ? [] : ['This recording has not been analyzed.'] };
      const names = task?.count_labels ?? {};
      const own = review.clinician_score;
      const joints = rom?.joints ?? [];
      // The lowest, highest and range of each joint are in the table of the joints and are not repeated among the measures.
      const measures = (result.measures ?? []).filter((measure) => joints.length === 0 || measure.group !== 'Range of motion');
      const groups = [...new Set(measures.map((measure) => measure.group))];
      const { counted, others } = checksOf(model);
      const checks = (shown, quiet) => h('ul', { class: quiet ? 'checks checks--quiet' : 'checks' }, byLabel(shown).map(([name, group]) => h('li', null,
        h('div', { class: 'checks__head' }, h('strong', null, name), statusNode(worstOf(group.map((item) => item.status)))),
        checkTexts(group))));
      const marks = [...review.marks].sort((a, b) => a.t - b.t);
      const angle = (value) => (value === null || value === undefined ? '—' : formatNumber(value));

      replace(element,
        h('p', { class: 'print-title' }, `Dexterity test results: ${patient}`),
        h('h1', null, started ? `${formatLongDate(started)}, ${formatClock(started)}` : result.recording.name),
        h('p', { class: 'sheet__facts' }, `Test: ${test} · Hand: ${hand}`),

        h('section', null,
          h('h2', null, task?.outcome_label ?? 'Test score'),
          h('div', { class: 'score__value' }, valueNode(unsaid(outcome, asking), { reasonsShown: true })),
          task?.trial && h('p', null, trialEnding(task.trial.status)),
          h('dl', { class: 'score__counts' },
            Object.entries(task?.counts ?? {}).map(([key, value]) => [h('dt', null, names[key] ?? key), h('dd', null, valueNode(unsaid(value, asking), { reasonsShown: true }))]),
            own && [h('dt', null, 'Your own score'),
              h('dd', null, withUnit(formatNumber(own.value), unitFor(own.value, own.unit)) + (own.method ? ` (${own.method})` : ''))]),
          h('p', null, trial)),

        measures.length > 0 && h('section', null,
          h('h2', null, 'Measures'),
          groups.map((group) => [
            h('h3', null, group),
            h('table', { class: 'table table--compact' }, h('tbody', null, measures.filter((measure) => measure.group === group).map((measure) => h('tr', null,
              h('th', { scope: 'row' }, measure.label),
              h('td', null, valueNode(measure.value, { reasonsShown: true })),
              h('td', { class: 'muted' }, spreadLine(measure))))))])),

        joints.length > 0 && h('section', null,
          h('h2', null, 'Range of motion'),
          h('table', { class: 'table table--compact' },
            h('thead', null, h('tr', null, ['Joint', 'Lowest', 'Highest', 'Range', 'Typical', 'Status'].map((title, i) => h('th', { scope: 'col' },
              i > 0 && i < 5 ? `${title} (${joints[0].unit ?? 'deg'})` : title)))),
            h('tbody', null, joints.map((joint) => h('tr', null,
              h('th', { scope: 'row' }, joint.label),
              ['min', 'max', 'range', 'typical'].map((key) => h('td', null, angle(joint[key]))),
              h('td', null, statusNode(joint.status), joint.status !== 'measured' && joint.reasons.map((reason) => h('div', { class: 'muted' }, reason)))))))),

        quality && h('section', { class: 'sheet__trust' },
          h('h2', null, 'How far to trust this recording'),
          h('p', null, 'Overall: ', statusNode(quality.overall)),
          checks(counted, false),
          others.length > 0 && [h('h3', { class: 'checks__aside' }, 'Not counted in Overall'), checks(others, true)]),

        (note.trim() || marks.length > 0 || review.excluded) && h('section', { class: 'sheet__notes' },
          note.trim() && [h('h2', null, 'Note'), h('p', { class: 'sheet__note' }, note)],
          marks.length > 0 && [h('h2', null, 'Your marks'),
            h('ul', { class: 'sheet__marks' }, marks.map((mark) => h('li', null, [markSpan(mark), markText(mark)].filter(Boolean).join(': '))))],
          review.excluded && h('p', null, 'Left out of comparisons.')));
    },
  };
}
