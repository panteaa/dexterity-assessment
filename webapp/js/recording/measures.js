/**
 * The measures of a recording in three places: the headline tiles of the Overview
 * tab, every measure by group on the Measures tab, and the joints on the Range of
 * motion tab. The lowest, highest and range of each joint are measures too, and
 * the result lists them as such; here they are shown once, as the joint's row on
 * the Range of motion tab, and the Measures tab points there.
 *
 * A measure's name is a few words. Its definition, what it is based on in this
 * recording, its spread and the number of repetitions behind it are in the hover
 * help of the name.
 */

import { h, popover, replace } from '../dom.js';
import { formatNumber } from '../format.js';
import { term, tip, tipLines } from '../tip.js';
import { statusNode, valueNode } from '../trust.js';
import { sparkline } from './curves.js';
import { spreadLine } from './scorecard.js';

/** @typedef {import('./model.js').RecordingModel} RecordingModel */
/** @typedef {import('../types.js').Measure} Measure */

/** At most this many measures are shown as tiles. */
const TILES = 4;
/** How long a measure pointed to from elsewhere stays highlighted, in milliseconds. */
const HIGHLIGHT_MS = 4000;

const ROM_COLUMNS = [
  ['min', 'Lowest', 'The lowest angle the joint reached in the timed part, leaving out the most extreme 2 percent.'],
  ['max', 'Highest', 'The highest angle the joint reached in the timed part, leaving out the most extreme 2 percent.'],
  ['range', 'Range', 'From the lowest angle to the highest: how far the joint moved.'],
  ['typical', 'Typical', 'The middle angle: the joint was below it half of the time and above it the other half.'],
];

/** The group of the measures that the Range of motion tab shows joint by joint. */
const ROM_GROUP = 'Range of motion';

/**
 * The joint a key refers to: a joint's own key, or that of its lowest, highest or
 * range among the measures ("rom_<joint>_min").
 * @param {string} key
 */
export function jointKey(key) {
  return key.replace(/^rom_/, '').replace(/_(min|max|range)$/, '');
}

/** Everything a measure's name leaves unsaid, for its hover help. */
function measureTip(measure) {
  return tipLines(measure.definition, measure.detail, capitalizeFirst(spreadLine(measure)));
}

function capitalizeFirst(text) {
  return text ? text.charAt(0).toUpperCase() + text.slice(1) : text;
}

/** @param {Measure} measure */
function tile(measure) {
  return h('div', { class: 'tile' },
    h('h3', { class: 'tile__label' }, term(measure.label, measureTip(measure))),
    valueNode(measure.value),
    h('div', { class: 'tile__spread' }, spreadLine(measure)));
}

/**
 * @param {object} options
 * @param {(key: string) => void} options.onPlot  Draw a curve on the timeline, by its key.
 * @param {() => void} options.onRom              Show the Range of motion tab.
 * @returns {{tiles: HTMLElement, all: HTMLElement, rom: HTMLElement, update: (model: RecordingModel) => void,
 *   locate: (key: string) => 'measures'|'rom'|null, highlight: (key: string) => void}}
 */
export function createMeasures({ onPlot, onRom }) {
  const tiles = h('div', { class: 'tiles' });
  const groups = h('div', { class: 'measures__groups' });
  const none = h('p', { class: 'muted', hidden: true }, 'No measure has these words in its name.');
  const find = h('input', { class: 'input input--small measures__find', type: 'search', placeholder: 'Find a measure', 'aria-label': 'Find a measure',
    oninput: filter });
  const all = h('div', { class: 'measures' }, h('div', { class: 'measures__bar' }, find, none), groups);
  const rom = h('div', { class: 'rom' });
  let highlighted = null;
  let fading = 0;

  /** Show the measures whose name or group contains every word typed. */
  function filter() {
    const words = find.value.toLowerCase().split(/\s+/).filter(Boolean);
    let shown = 0;
    for (const section of groups.children) {
      let inSection = 0;
      for (const row of section.querySelectorAll('tbody tr')) {
        const match = words.every((word) => row.dataset.words.includes(word));
        row.hidden = !match;
        inSection += match;
      }
      section.hidden = inSection === 0;
      shown += inSection;
    }
    none.hidden = shown > 0 || groups.children.length === 0;
  }

  function renderAll(measures, joints) {
    const names = [...new Set(measures.map((measure) => measure.group))];
    const rows = (group) => measures.filter((m) => m.group === group).map((measure) => h('tr',
      { dataset: { measure: measure.key, words: `${measure.label} ${group}`.toLowerCase() } },
      h('th', { scope: 'row' }, term(measure.label, measureTip(measure))),
      h('td', null, valueNode(measure.value))));
    // The joints have their own tab: one line represents their measures here, and the search finds it by a joint's name.
    const pointer = () => h('tr', { dataset: { words: `${ROM_GROUP} ${joints.map((joint) => joint.label).join(' ')}`.toLowerCase() } },
      h('th', { scope: 'row' }, `Lowest, highest and range of ${joints.length} joint angles`),
      h('td', null, h('button', { class: 'link', type: 'button', onclick: onRom }, 'On the Range of motion tab')));
    replace(groups, measures.length === 0
      ? h('p', { class: 'muted' }, 'This recording has no measures yet. They are computed at the end of its analysis.')
      : names.map((group) => h('section', { class: 'measures__group' },
        h('h3', null, group),
        h('table', { class: 'table table--compact measures__table' },
          h('tbody', null, group === ROM_GROUP && joints.length > 0 ? pointer() : rows(group))))));
    filter();
  }

  function renderRom(model) {
    const report = model.result.rom;
    const joints = report?.joints ?? [];
    if (joints.length === 0) {
      replace(rom, h('p', { class: 'muted' }, model.result.measures
        ? 'This recording has no range-of-motion results. They are computed when it is analyzed again with this version of the software.'
        : 'This recording has no range-of-motion results yet. They are computed at the end of its analysis.'));
      return;
    }
    // One scale for every joint, so that the bars can be compared down the column.
    const known = joints.filter((joint) => joint.min !== null && joint.max !== null);
    const lo = Math.min(0, ...known.map((joint) => joint.min));
    const hi = Math.max(lo + 10, ...known.map((joint) => joint.max));
    const [from, to] = [Math.floor(lo / 10) * 10, Math.ceil(hi / 10) * 10];
    const share = (angle) => `${(100 * (angle - from)) / (to - from)}%`;
    const unit = joints[0].unit ?? 'deg';

    const row = (joint) => {
      const curve = joint.series ? model.curves.find((one) => one.key === joint.series) : null;
      const plot = () => onPlot(joint.series);
      const cell = (key) => h('td', { class: 'rom__number', dataset: { column: key } },
        valueNode({ value: joint[key] ?? null, unit: '', status: joint.status, reasons: joint.reasons }, { compact: true }));
      return h('tr', { dataset: { joint: joint.key } },
        h('th', { scope: 'row' }, term(joint.label, tipLines(joint.definition, joint.n > 0 && `From ${joint.n} moments of the timed part.`))),
        ROM_COLUMNS.map(([key]) => cell(key)),
        // The bar also shows the typical angle, for a table too narrow for that column.
        h('td', { class: 'rom__bar-cell' }, joint.min !== null && joint.max !== null && tip(h('div', { class: `rom__bar rom__bar--${joint.status}`, role: 'img',
          'aria-label': `From ${formatNumber(joint.min)} to ${formatNumber(joint.max)} ${unit}` + (joint.typical !== null ? `, typical ${formatNumber(joint.typical)} ${unit}` : '') },
        h('span', { class: 'rom__span', style: `left: ${share(joint.min)}; width: calc(${share(joint.max)} - ${share(joint.min)})` }),
        from < 0 && h('span', { class: 'rom__zero', style: `left: ${share(0)}` }),
        joint.typical !== null && h('span', { class: 'rom__typical', style: `left: ${share(joint.typical)}` })),
        `From ${formatNumber(joint.min)} to ${formatNumber(joint.max)} ${unit}` + (joint.typical !== null ? `; typical (dark line) ${formatNumber(joint.typical)} ${unit}` : ''))),
        h('td', { class: 'rom__status' }, statusNode(joint.status, joint.reasons)),
        h('td', { class: 'rom__curve' }, curve && tip(h('button', { class: 'rom__plot', type: 'button',
          'aria-label': `Plot on the timeline: ${joint.label}`, onclick: plot }, sparkline(curve), h('span', null, 'Plot')),
        'The angle through the recording. Select to plot it on the timeline.')));
    };

    replace(rom,
      (report.notes ?? []).length > 0 && h('div', { class: 'rom__about' }, popover('About these angles',
        report.notes.map((note) => h('p', null, note)), { align: 'left', tipText: 'How the angles are worked out and how far to trust them.' })),
      h('div', { class: 'table-scroll' }, h('table', { class: 'table table--compact rom__table' },
        h('thead', null, h('tr', null,
          tip(h('th', { scope: 'col' }, 'Joint'), 'Rest the pointer on a joint to read how its angle is defined.'),
          ROM_COLUMNS.map(([key, title, help]) => tip(h('th', { scope: 'col', class: 'rom__number', dataset: { column: key } }, `${title} (${unit})`), help)),
          tip(h('th', { scope: 'col' }, h('span', { class: 'rom__scale' }, h('span', null, formatNumber(from)), h('span', null, `${formatNumber(to)} ${unit}`))),
            'Every joint on one scale: the bar runs from the lowest angle to the highest, and the dark line marks the typical angle.'
              + (from < 0 ? ' The thin line marks 0.' : '')),
          tip(h('th', { scope: 'col' }, 'Status'), 'How far the angles of this joint can be trusted. Rest the pointer on it to read why.'),
          tip(h('th', { scope: 'col' }, 'Over time'), 'The angle through the recording. Select one to plot it on the timeline.'))),
        h('tbody', null, joints.map(row)))));
  }

  return {
    tiles,
    all,
    rom,
    /** @param {RecordingModel} model */
    update(model) {
      const measures = model.result.measures ?? [];
      replace(tiles, measures.filter((measure) => measure.headline).slice(0, TILES).map(tile));
      renderAll(measures, model.result.rom?.joints ?? []);
      renderRom(model);
    },
    /**
     * Where a measure or a joint is shown, by its key: on the Measures tab, on the Range of motion tab, or nowhere.
     * @param {string} key
     * @returns {'measures'|'rom'|null}
     */
    locate(key) {
      if ([...groups.querySelectorAll('tr')].some((row) => row.dataset.measure === key)) return 'measures';
      return [...rom.querySelectorAll('tr')].some((row) => row.dataset.joint === jointKey(key)) ? 'rom' : null;
    },
    /**
     * Highlight a measure or a joint briefly and scroll it into view. Its tab must be showing.
     * @param {string} key
     */
    highlight(key) {
      clearTimeout(fading);
      highlighted?.classList.remove('is-highlighted');
      // A measure hidden by the search is shown again.
      find.value = '';
      filter();
      highlighted = [...groups.querySelectorAll('tr'), ...rom.querySelectorAll('tr')]
        .find((row) => row.dataset.measure === key || row.dataset.joint === jointKey(key)) ?? null;
      if (!highlighted) return;
      highlighted.classList.add('is-highlighted');
      highlighted.scrollIntoView({ block: 'center' });
      fading = setTimeout(() => highlighted?.classList.remove('is-highlighted'), HIGHLIGHT_MS);
    },
  };
}
