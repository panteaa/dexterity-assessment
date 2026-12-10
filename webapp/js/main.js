/**
 * Start-up: shows the view that belongs to the address, keeps the bar at the top
 * up to date, and watches the analysis queue. Where the installed app runs the
 * server, the bar has a Quit button that stops it.
 *
 * A view is a module with one function, `mount(container, route, context)`. It
 * fills the container and may return a function that tidies up when the user
 * leaves (stopping playback, removing key handlers). `context.signal` is aborted at
 * the same moment, which cancels the view's requests and marks any late answer
 * as unwanted.
 */

import { api } from './api.js';
import { h, notice, replace } from './dom.js';
import { plural, stepProgress } from './format.js';
import { onJobs, refreshJobs } from './jobs.js';
import { link, parseRoute } from './router.js';
import { TEXT_SIZES, display } from './store.js';
import { tip } from './tip.js';
import { trustLegend } from './trust.js';
import * as compare from './views/compare.js';
import * as note from './views/note.js';
import * as patient from './views/patient.js';
import * as patients from './views/patients.js';
import * as recording from './views/recording.js';
import * as settings from './views/settings.js';
import * as setup from './views/setup.js';

const VIEWS = { patients, patient, recording, compare, note, settings, setup };
const APP_NAME = 'Dexterity assessment';

const main = document.getElementById('view');
let leave = () => {};

/**
 * Show where the user is, as links back up the hierarchy.
 * @param {Array<{label: string, href?: string}>} crumbs  The last one is the current page.
 */
function setCrumbs(crumbs) {
  replace(document.getElementById('crumbs'), crumbs.map((crumb, i) => [
    i > 0 && h('span', { class: 'topbar__separator', 'aria-hidden': 'true' }, '›'),
    crumb.href ? h('a', { href: crumb.href }, crumb.label) : h('span', { 'aria-current': 'page' }, crumb.label),
  ]));
  document.title = crumbs.length ? `${crumbs[crumbs.length - 1].label} – ${APP_NAME}` : APP_NAME;
}

function show() {
  leave();
  const route = parseRoute(location.hash);
  const controller = new AbortController();
  replace(main);
  window.scrollTo(0, 0);

  let tidy;
  if (VIEWS[route.view]) {
    tidy = VIEWS[route.view].mount(main, route, { signal: controller.signal, setCrumbs });
  } else {
    setCrumbs([{ label: 'Page not found' }]);
    replace(main, notice('This page does not exist', 'The address may have been mistyped.',
      h('a', { class: 'button', href: link.patients() }, 'Go to the patient list')));
  }
  leave = () => {
    controller.abort();
    tidy?.();
  };
  // Keyboard and screen-reader users start at the top of the new view.
  main.focus({ preventScroll: true });
}

function showJobs(jobs) {
  const element = document.getElementById('jobs');
  if (!jobs.running) {
    element.textContent = jobs.queued.length ? `${plural(jobs.queued.length, 'recording')} waiting to be analyzed` : '';
    return;
  }
  element.textContent = `Analyzing ${jobs.running.patient}: ${stepProgress(jobs.running).toLowerCase()}`
    + (jobs.queued.length ? ` (${jobs.queued.length} more waiting)` : '');
}

/** Stop the installed app, asking first while a recording is being analyzed. */
async function quit() {
  try {
    const jobs = await api.jobs();
    if ((jobs.running || jobs.queued.length > 0) && !window.confirm('A recording is being analyzed. Quitting stops the analysis. '
      + 'The steps it has finished are kept, and the rest runs when the recording is analyzed again. Quit anyway?')) return;
    await api.quit();
  } catch (error) {
    window.alert(error.message);
    return;
  }
  leave();
  leave = () => {};
  window.removeEventListener('hashchange', show);
  document.getElementById('quit').hidden = true;
  setCrumbs([{ label: 'Stopped' }]);
  replace(main, h('div', { class: 'page' }, notice('The app has stopped', 'You can close this tab. To use the app again, open '
    + 'Dexterity Assessment from Applications on a Mac or from the Start menu on Windows.')));
}

/** The three text sizes in the bar at the top: one letter each, drawn at its size. */
function textSizeControl() {
  const names = { small: 'Small', medium: 'Medium', large: 'Large' };
  const buttons = Object.keys(TEXT_SIZES).map((size) => tip(h('button', { class: `textsize__button textsize__button--${size}`, type: 'button',
    'aria-label': `Text size: ${names[size]}`, onclick: () => display.set({ textSize: size }) }, 'A'), `${names[size]} text`));
  const mark = () => Object.keys(TEXT_SIZES).forEach((size, i) => buttons[i].setAttribute('aria-pressed', String(size === display.get().textSize)));
  display.subscribe(mark);
  mark();
  replace(document.getElementById('text-size'), buttons);
}

textSizeControl();
document.getElementById('quit').addEventListener('click', quit);
api.system().then((system) => { document.getElementById('quit').hidden = !system.can_quit; }, () => {});

replace(document.getElementById('legend'), trustLegend());
onJobs(showJobs);
refreshJobs();
window.addEventListener('hashchange', show);
show();
