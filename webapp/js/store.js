/**
 * The small amount of state kept in the browser.
 *
 * Everything that belongs to a patient's record (review, notes, marks) and every
 * setting of the installation, the reviewer's name among them, is stored by the
 * server. The browser remembers only how this person likes the screen set up.
 */

/**
 * A value that can be read, replaced in part, and watched.
 * @template T
 * @param {T} initial
 */
function createStore(initial) {
  let state = initial;
  const listeners = new Set();
  return {
    /** @returns {T} */
    get: () => state,
    /** @param {Partial<T>} patch */
    set(patch) {
      state = { ...state, ...patch };
      for (const listener of [...listeners]) listener(state);
    },
    /** @param {(state: T) => void} listener @returns {() => void} Call to stop listening. */
    subscribe(listener) {
      listeners.add(listener);
      return () => listeners.delete(listener);
    },
  };
}

const DISPLAY_KEY = 'ue-assess.display';

/**
 * @typedef {object} Display
 * @property {boolean} overlayHand        Draw the tested hand on the videos.
 * @property {boolean} overlayOtherHands  Draw every other hand in view.
 * @property {boolean} overlayApparatus   Draw the test equipment.
 * @property {number} speed               Playback speed.
 * @property {boolean} sceneLarge         The 3D view is the large picture, with the videos small beside it, rather
 *   than a small picture under the score or, where the window has room, beside the videos.
 * @property {boolean} siteLanes          Show one timeline row per hole, peg place or compartment.
 * @property {string[]} hiddenEventKinds  Kinds of event hidden on the timeline.
 * @property {'newest'|'oldest'} order    Which day comes first in a patient's list.
 * @property {'small'|'medium'|'large'} textSize  The size of the text of the whole app.
 * @property {Object<string, string>} tabs  The tab last selected in each set of tabs (`tabs()` in dom.js), by its id.
 * @property {boolean|null} assistantOpen The Assistant panel beside a recording is open; null until the user
 *   chooses, and until then the width of the window decides.
 * @property {number|null} topShare      The share of a recording's height above its tabs that the videos take, as set
 *   by dragging the divider; null until then, and the page decides.
 * @property {boolean} reportRom          A report on several recordings includes the range of motion of each.
 * @property {string} [reportFormat]      The format last chosen for a report (FORMATS in assistant/server.js).
 * @property {Object<string, Object<string, string[]>>} [measures]  The measures chosen on the Trends and Compare tabs:
 *   by tab ('trends' or 'compare'), then by test, the keys of the rows shown (patient/measures.js).
 * @property {string[]} curves            The curves drawn on a recording's timeline, at most two, by their keys.
 * @property {boolean} phaseBands         Show when the hand was moving and when it was handling something.
 * @property {boolean} guideOpen         The guide at the top of the patient list is open.
 * @property {boolean} cycleRow           Show the numbered pegs, blocks or turns on the timeline.
 * @property {Array<{key: string, label: string}>} markKeys  The keys of the keyboard marking mode and the label each gives.
 */

/** @type {Display} */
const DISPLAY_DEFAULTS = {
  overlayHand: true,
  overlayOtherHands: true,
  overlayApparatus: true,
  speed: 1,
  sceneLarge: false,
  siteLanes: false,
  hiddenEventKinds: [],
  order: 'newest',
  textSize: 'medium',
  tabs: {},
  assistantOpen: null,
  topShare: null,
  reportRom: false,
  curves: ['wrist_speed'],
  phaseBands: false,
  cycleRow: true,
  guideOpen: true,
  markKeys: [
    { key: '1', label: 'Drop' },
    { key: '2', label: 'Compensation' },
    { key: '3', label: 'Tremor' },
    { key: '4', label: 'Rest' },
    { key: '5', label: 'Other' },
  ],
};

// Browsers can refuse storage (private windows, strict settings). The app then
// simply starts from the defaults each time.
function storedDisplay() {
  try {
    return JSON.parse(localStorage.getItem(DISPLAY_KEY)) ?? {};
  } catch {
    return {};
  }
}

function storeDisplay(state) {
  try {
    localStorage.setItem(DISPLAY_KEY, JSON.stringify(state));
  } catch {
    // Nothing to do: the preference lasts until the page is closed.
  }
}

/** Display preferences, remembered between visits. */
export const display = createStore({ ...DISPLAY_DEFAULTS, ...storedDisplay() });
display.subscribe(storeDisplay);

/** The text sizes on offer, as the size of the root font; every other size in the stylesheet follows it. */
export const TEXT_SIZES = { small: '14px', medium: '15px', large: '17px' };

function applyTextSize({ textSize }) {
  document.documentElement.style.setProperty('--text-size', TEXT_SIZES[textSize] ?? TEXT_SIZES.medium);
}
display.subscribe(applyTextSize);
applyTextSize(display.get());

// The reviewer's name is a setting kept by the server. A copy that an earlier
// version of the app left in this browser is removed, so that no name stays here.
try {
  localStorage.removeItem('ue-assess.reviewer');
} catch {
  // Storage is refused: there is nothing to remove.
}
