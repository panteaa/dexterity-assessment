/**
 * The guide at the top of the first page: what the app does, the three tests it
 * scores, and the four steps from a recording to a report.
 *
 * It is open until the user closes it. The button that closes it stays in the same
 * place and opens it again, and the choice is remembered in this browser.
 */

import { h } from '../dom.js';
import { display } from '../store.js';
import { link } from '../router.js';

/** A drawing from fixed markup written in this file. Nothing from the server or the user goes through here. */
function drawing(markup) {
  const template = document.createElement('template');
  template.innerHTML = markup.trim();
  return template.content.firstElementChild;
}

// The tracked hand as the app draws it on the videos: one color per finger, over the pegboard.
const FINGERS = [
  ['thumb', [[82, 124], [62, 106], [50, 88], [42, 72]]],
  ['index', [[88, 84], [82, 58], [79, 40], [77, 26]]],
  ['middle', [[102, 80], [102, 50], [102, 30], [102, 14]]],
  ['ring', [[116, 84], [121, 58], [124, 40], [126, 28]]],
  ['little', [[128, 92], [138, 72], [144, 58], [148, 47]]],
];
const WRIST = [102, 142];

function handMarkup() {
  const bones = FINGERS.map(([name, joints]) => {
    const path = [WRIST, ...joints].map(([x, y], i) => `${i ? 'L' : 'M'}${x} ${y}`).join(' ');
    const dots = joints.map(([x, y]) => `<circle cx="${x}" cy="${y}" r="3.4"/>`).join('');
    return `<g stroke="var(--finger-${name})" fill="var(--finger-${name})"><path d="${path}" fill="none" stroke-width="3" `
      + `stroke-linecap="round" stroke-linejoin="round"/>${dots}</g>`;
  }).join('');
  const holes = [0, 1, 2].flatMap((row) => [0, 1, 2].map((column) =>
    `<circle cx="${226 + column * 22}" cy="${84 + row * 22}" r="5.5" fill="${row === 0 ? 'var(--scene-equipment)' : 'none'}"/>`)).join('');
  return `<svg viewBox="0 0 320 170" role="img" aria-label="A tracked hand next to a pegboard">
    <rect width="320" height="170" rx="10" fill="var(--scene-ground)"/>
    <g stroke="var(--scene-grid)" stroke-width="1">
      <path d="M0 156H320M20 0V170M70 0V170M120 0V170M170 0V170M220 0V170M270 0V170" opacity="0.55"/>
    </g>
    <g stroke="var(--scene-equipment)" stroke-width="1.6" fill="none">
      <rect x="208" y="66" width="80" height="80" rx="5"/>${holes}
      <circle cx="194" cy="42" r="15" opacity="0.7"/>
    </g>
    ${bones}
    <circle cx="${WRIST[0]}" cy="${WRIST[1]}" r="4.6" fill="var(--hand-wrist)" stroke="var(--hand-outline)"/>
  </svg>`;
}

const grid = (count, size, gap, r) => Array.from({ length: count * count }, (_, i) =>
  `<circle cx="${size + (i % count) * gap}" cy="${size + Math.floor(i / count) * gap}" r="${r}"/>`).join('');

const TESTS = [
  {
    name: 'Nine-Hole Peg Test',
    scored: 'The time to put nine pegs in and take them out again.',
    icon: `<svg viewBox="0 0 48 48" aria-hidden="true"><rect x="5" y="5" width="38" height="38" rx="5"/>${grid(3, 14, 10, 2.6)}</svg>`,
  },
  {
    name: 'Box and Blocks Test',
    scored: 'The number of blocks carried over the partition in 60 seconds.',
    icon: '<svg viewBox="0 0 48 48" aria-hidden="true"><path d="M4 18V40H44V18M24 8V40"/>'
      + '<rect x="8" y="30" width="7" height="7"/><rect x="14" y="22" width="7" height="7"/><rect x="31" y="31" width="7" height="7"/></svg>',
  },
  {
    name: 'Functional Dexterity Test',
    scored: 'The time to turn over all sixteen pegs.',
    icon: `<svg viewBox="0 0 48 48" aria-hidden="true"><rect x="4" y="4" width="40" height="40" rx="5"/>${grid(4, 10.5, 9, 2.4)}</svg>`,
  },
];

const STEPS = [
  ['Record', 'Record the test with the two cameras and keep each patient in a folder of their own.'],
  ['Analyze', 'Open the patient and press Analyze. One recording takes a few minutes.'],
  ['Check', 'Open the recording. Play it, and check the start, the end and each event against the video. Correct what is wrong.'],
  ['Follow', 'Trends and Compare show the change between visits. The Assistant writes the report.'],
];

/**
 * The button that opens and closes the guide, and the guide itself.
 * @returns {{toggle: HTMLButtonElement, element: HTMLElement}}
 */
export function welcome() {
  const element = h('section', { class: 'welcome', 'aria-label': 'Guide' },
    h('div', { class: 'welcome__lead' },
      h('div', { class: 'welcome__words' },
        h('h2', { class: 'welcome__title' }, 'Three hand tests, scored from video'),
        h('p', null, 'The app times or counts the test from two depth cameras. It shows the moments it used, so you can check '
          + 'each one against the recording, and it marks every number it is unsure of.'),
        h('p', { class: 'welcome__small' }, 'New here? Follow the four steps below, or see ',
          h('a', { href: link.settings() }, 'Settings'), ' for the folders and the cameras.')),
      drawing(handMarkup())),
    h('ul', { class: 'welcome__tests' }, TESTS.map((test) => h('li', { class: 'welcome__test' },
      drawing(test.icon), h('div', null, h('strong', null, test.name), h('span', null, test.scored))))),
    h('ol', { class: 'welcome__steps' }, STEPS.map(([name, text], index) => h('li', { class: 'welcome__step' },
      h('span', { class: 'welcome__number', 'aria-hidden': 'true' }, index + 1),
      h('div', null, h('strong', null, name), h('span', null, text))))));

  const toggle = h('button', { class: 'button', type: 'button', onclick: () => display.set({ guideOpen: !display.get().guideOpen }) });
  function show() {
    const open = display.get().guideOpen;
    element.hidden = !open;
    toggle.textContent = open ? 'Close the guide' : 'Show the guide';
    toggle.setAttribute('aria-expanded', String(open));
  }
  show();
  return { toggle, element, show };
}
