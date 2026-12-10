/**
 * Choosing which measures a tab shows.
 *
 * A comparison holds dozens of measures; a tab shows the score and a chosen few.
 * The choice is made per test, since each test has measures of its own, and is
 * remembered as a display preference, separately for the trends and the table.
 *
 * Each joint's range of motion comes as three measures: its lowest angle, its
 * highest and its range. The list offers a joint once, as its range, with the
 * lowest and the highest as two small boxes after it.
 */

import { h } from '../dom.js';
import { display } from '../store.js';
import { tip } from '../tip.js';

/** @typedef {import('../types.js').CompareRow} CompareRow */

/** Heading of the counts that describe the recordings or the evidence, not the patient. */
export const ABOUT_THE_RECORDINGS = 'About the recordings, not the patient';

/** The group of the joints' measures, whose keys are "rom_<joint>_min", "_max" and "_range". */
const ROM_GROUP = 'Range of motion';
const ROM_KEY = /^rom_(.+)_(min|max|range)$/;

/** The joint and the part (min, max or range) of a range-of-motion row, or null for any other measure. */
function jointPart(row) {
  const parts = row.group === ROM_GROUP ? ROM_KEY.exec(row.key) : null;
  return parts && { joint: parts[1], part: parts[2] };
}

/**
 * The keys of the rows that show the measures named: a joint named by its own key,
 * as a report names it, is shown as its range.
 * @param {Iterable<string>} keys
 * @returns {Set<string>}
 */
export function rowKeys(keys) {
  return new Set([...keys].flatMap((key) => [key, `rom_${key}_range`]));
}

/** Whether any recording has a number for this row. */
export function hasValues(row) {
  return row.values.some((value) => value !== null && value.value !== null);
}

/**
 * The rows of a group that can be chosen: every row after the score that some
 * recording has a value for.
 * @param {import('../types.js').CompareGroup} group
 */
export function choosable(group) {
  return group.rows.slice(1).filter(hasValues);
}

/**
 * The keys of the measures chosen for a test: those remembered, else the headline ones.
 * @param {'trends'|'compare'} tab
 * @param {import('../types.js').CompareGroup} group
 * @returns {Set<string>}
 */
export function chosenFor(tab, group) {
  const remembered = display.get().measures?.[tab]?.[group.task];
  const rows = choosable(group);
  return new Set(Array.isArray(remembered) ? remembered : rows.filter((row) => row.headline).map((row) => row.key));
}

function remember(tab, task, keys) {
  const measures = display.get().measures ?? {};
  display.set({ measures: { ...measures, [tab]: { ...measures[tab], [task]: [...keys] } } });
}

/**
 * The button that opens the list of measures to choose from, grouped as the server groups them.
 * @param {object} options
 * @param {'trends'|'compare'} options.tab
 * @param {import('../types.js').CompareGroup} options.group
 * @param {(chosen: Set<string>) => void} options.onChange  The choice changed; it has been remembered.
 * @returns {HTMLElement}
 */
export function measurePicker({ tab, group, onChange }) {
  const rows = choosable(group);
  const chosen = chosenFor(tab, group);
  const count = () => rows.filter((row) => chosen.has(row.key)).length;
  const summary = tip(h('summary', { class: 'button button--small picker__button' }),
    'Choose which measures are shown. The choice is remembered for this test.');
  const label = () => { summary.textContent = `Measures (${count()} of ${rows.length})`; };
  const changed = () => {
    remember(tab, group.task, chosen);
    label();
    onChange(new Set(chosen));
  };
  const boxes = [];
  const box = (row) => {
    const input = h('input', { type: 'checkbox', checked: chosen.has(row.key), onchange: () => {
      if (input.checked) chosen.add(row.key);
      else chosen.delete(row.key);
      changed();
    } });
    boxes.push([row, input]);
    return input;
  };
  const choice = (row, name = row.label) => tip(h('label', { class: 'checkbox picker__choice' }, box(row), row.unit ? `${name} (${row.unit})` : name),
    row.definition);
  /** The joints of the group: each as its range, with its lowest and highest angle as two small boxes after it. */
  const jointChoices = (members) => {
    const joints = new Map();
    for (const row of members) {
      const { joint, part } = jointPart(row);
      joints.set(joint, { ...joints.get(joint), [part]: row });
    }
    return [...joints.values()].map(({ range, min, max }) => (range
      ? h('div', { class: 'picker__joint' },
        // The server names the three "<joint>: lowest", ": highest" and ": range".
        choice(range, range.label.replace(/: [^:]*$/, '')),
        h('span', { class: 'picker__ends' }, [[min, 'lowest'], [max, 'highest']].map(([row, word]) => row
          && tip(h('label', { class: 'checkbox picker__end' }, box(row), word), row.definition))))
      : [min, max].filter(Boolean).map((row) => choice(row))));
  };
  /** Everything but the lowest and highest angles of the joints, which are added one by one. */
  const broad = rows.filter((row) => !['min', 'max'].includes(jointPart(row)?.part));
  const setAll = (keys) => {
    chosen.clear();
    for (const key of keys) chosen.add(key);
    for (const [row, input] of boxes) input.checked = chosen.has(row.key);
    changed();
  };
  const ofPatient = rows.filter((row) => !row.diagnostic);
  const ofRecordings = rows.filter((row) => row.diagnostic);
  const groups = [...new Set(ofPatient.map((row) => row.group))].map((name) => [name, ofPatient.filter((row) => row.group === name)]);
  if (ofRecordings.length > 0) groups.push([ABOUT_THE_RECORDINGS, ofRecordings]);

  const details = h('details', { class: 'picker' }, summary,
    h('div', { class: 'picker__list' },
      h('div', { class: 'picker__all' },
        h('button', { class: 'link', type: 'button', onclick: () => setAll(rows.filter((row) => row.headline).map((row) => row.key)) }, 'Main ones'),
        tip(h('button', { class: 'link', type: 'button', onclick: () => setAll(broad.map((row) => row.key)) }, 'All'),
          broad.length < rows.length ? 'Every measure; of each joint, its range.' : null),
        h('button', { class: 'link', type: 'button', onclick: () => setAll([]) }, 'None')),
      groups.map(([name, members]) => h('fieldset', { class: 'picker__group' }, h('legend', null, name),
        members.every(jointPart) ? jointChoices(members) : members.map((row) => choice(row))))));
  label();
  // The list closes when the user goes on to something else: a press outside it, or
  // the Tab key leaving it. (Not when the focus leaves the list: on a click Safari
  // does not focus a check box but moves the focus to whatever around the list can
  // take it, which would close the list before the click reaches the box.)
  const outside = (event) => { if (details.open && !details.contains(event.target)) details.open = false; };
  const tabbedAway = (event) => {
    if (details.open && !details.contains(event.target) && event.target instanceof Element && event.target.matches(':focus-visible')) details.open = false;
  };
  // Esc is heard on the whole page, for the same reason: after a click on a box in
  // Safari the focus is outside the list, and a key pressed then never passes through it.
  const escape = (event) => {
    if (event.key !== 'Escape' || !details.open) return;
    details.open = false;
    summary.focus();
  };
  details.addEventListener('toggle', () => {
    const listen = details.open ? 'addEventListener' : 'removeEventListener';
    document[listen]('pointerdown', outside);
    document[listen]('focusin', tabbedAway);
    document[listen]('keydown', escape);
  });
  return details;
}
