/**
 * The patient list: the first thing a clinician sees.
 *
 * A patient is a folder in one of the data folders. The list can be narrowed by
 * typing part of the name or number, and shows at a glance how much has been
 * recorded for each patient and what is still waiting to be analyzed.
 */

import { api } from '../api.js';
import { confirmation, h, loading, notice, replace } from '../dom.js';
import { formatDate, naturalCompare, plural, testName } from '../format.js';
import { onJobs } from '../jobs.js';
import { link } from '../router.js';
import { display } from '../store.js';
import { tip } from '../tip.js';
import { welcome } from './welcome.js';

/** @typedef {import('../types.js').PatientRow} PatientRow */

/** What is left to do for a patient, as one short line; nothing when everything is analyzed, the usual case. */
function analysisSummary(patient) {
  return [
    patient.running > 0 && `${patient.running} being analyzed`,
    patient.waiting > 0 && `${patient.waiting} to analyze`,
    patient.failed > 0 && `${patient.failed} failed`,
  ].filter(Boolean).join(', ');
}

/** The day a patient was recorded, or the first and the last of several. */
function recorded(patient) {
  if (!patient.first) return 'Not known';
  const [first, last] = [formatDate(patient.first), formatDate(patient.last)];
  return first === last ? first : `${first} to ${last}`;
}

function patientRow(patient) {
  const tests = Object.entries(patient.tests).sort(([a], [b]) => naturalCompare(a, b));
  const open = link.patient(patient.id);
  return h('tr', { class: 'table__row--link', onclick: () => { location.hash = open; } },
    h('th', { scope: 'row' }, h('a', { href: open, onclick: (event) => event.stopPropagation() }, patient.id)),
    h('td', null, patient.recordings),
    h('td', null, recorded(patient)),
    // The short names keep the row to one line; the tip spells them out.
    tip(h('td', null, tests.length ? tests.map(([test, count]) => `${test} (${count})`).join(', ') : 'Not named in the folders'),
      tests.map(([test, count]) => `${testName(test)}: ${plural(count, 'recording')}`).join('\n')),
    h('td', { class: patient.failed > 0 ? 'attention' : null }, analysisSummary(patient)));
}

/**
 * @param {HTMLElement} container
 * @param {import('../router.js').Route} route
 * @param {{signal: AbortSignal, setCrumbs: Function}} context
 */
export function mount(container, route, { signal, setCrumbs }) {
  setCrumbs([{ label: 'Patients' }]);

  /** @type {PatientRow[]|null} */
  let patients = null;
  /** @type {import('../types.js').System|null} */
  let system = null;

  const list = h('div');
  // What has to be done before there is a list (set-up, a folder to choose) stands above the guide.
  const first = h('div');
  const guide = welcome();
  const stopGuide = display.subscribe(guide.show);
  const rescanned = confirmation();
  const search = h('input', { id: 'patient-search', class: 'input input--search', type: 'search', autocomplete: 'off',
    placeholder: 'Name or number', oninput: render });
  const rescan = tip(h('button', { class: 'button', type: 'button', onclick: () => load(true) }, 'Rescan'),
    'Look through the data folders again now, for patients and recordings that were just added.');

  const toolbar = h('div', { class: 'toolbar' }, h('div', { class: 'field field--inline' }, h('label', { for: 'patient-search' }, 'Find a patient'), search));

  replace(container, h('div', { class: 'page' },
    h('div', { class: 'page__head' },
      h('h1', null, 'Patients'),
      h('div', { class: 'page__actions' }, rescanned.element, guide.toggle, rescan)),
    first,
    guide.element,
    toolbar,
    list));
  replace(list, loading('Looking for patients…'));

  async function load(refresh) {
    rescan.disabled = true;
    try {
      [patients, system] = await Promise.all([api.patients({ refresh, signal }), api.system(signal)]);
      patients.sort((a, b) => naturalCompare(a.id, b.id));
      render();
      if (refresh) rescanned.show(`Found ${plural(patients.length, 'patient')}`);
    } catch (error) {
      if (signal.aborted) return;
      replace(list, notice('The patient list could not be loaded', error.message,
        h('button', { class: 'button', type: 'button', onclick: () => load(false) }, 'Try again')));
    } finally {
      rescan.disabled = false;
    }
  }

  function render() {
    if (!patients) return;
    const settingsLink = h('a', { class: 'button', href: link.settings() }, 'Open Settings');
    const missing = system.data_folders.filter((folder) => !folder.exists).map((folder) => folder.path);
    const noModels = system.models_missing.length > 0;
    toolbar.hidden = patients.length === 0;
    replace(first);
    if (patients.length === 0) replace(list);

    if (system.data_folders.length === 0) {
      replace(first, noModels
        ? notice('Set up the app', 'Before the first analysis the app needs the hand model files and the folder where the '
          + 'recordings are kept. This is done once.', h('a', { class: 'button button--primary', href: link.setup() }, 'Set up'))
        : notice('No data folder has been chosen yet',
          'Tell the app where the recordings are kept. This is done once, in Settings.', settingsLink));
      return;
    }
    if (patients.length === 0 && missing.length > 0) {
      replace(first, notice('The data folder was not found',
        `${missing.join(', ')} cannot be reached. If the recordings are on an external drive, plug it in and press Rescan.`, settingsLink));
      return;
    }
    if (patients.length === 0) {
      replace(first, notice('No patients were found',
        `${system.data_folders.map((folder) => folder.path).join(', ')} holds no patient folders. The app expects one folder per patient, `
        + 'with that patient’s recordings inside it.', settingsLink));
      return;
    }

    const wanted = search.value.trim().toLowerCase();
    const shown = patients.filter((patient) => patient.id.toLowerCase().includes(wanted));
    replace(list,
      noModels && h('p', { class: 'banner' }, 'The hand model files are not on this computer yet, so recordings cannot be analyzed. ',
        h('a', { href: link.setup() }, 'Get the model files')),
      missing.length > 0 && h('p', { class: 'banner' },
        `${missing.join(', ')} cannot be reached, so patients kept there are not listed. If it is an external drive, plug it in and press Rescan.`),
      shown.length === 0
        ? h('p', null, `No patient matches “${search.value.trim()}”.`)
        : h('div', { class: 'table-scroll' }, h('table', { class: 'table' },
          h('thead', null, h('tr', null,
            [['Patient', 'The name of the patient’s folder. Opens the patient.'], ['Recordings'], ['Recorded', 'The first and the last day of recording.'],
              ['Tests', 'How many recordings of each test, by the names of their folders.'],
              ['Still to analyze', 'Recordings that are not analyzed yet, are being analyzed, or whose analysis failed.'],
            ].map(([title, says]) => tip(h('th', { scope: 'col' }, title), says)))),
          h('tbody', null, shown.map(patientRow)))));
  }

  const stopListening = onJobs((jobs, finished) => {
    if (finished.length > 0) load(false);
  });
  load(false);
  return () => {
    stopListening();
    stopGuide();
  };
}
