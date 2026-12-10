/**
 * Set-up: what the app needs before the first analysis, for a clinician without a
 * terminal.
 *
 * The hand model files are fetched from their publishers with a button, the only
 * time the app uses the internet, or copied from a folder for a computer without
 * internet; the server checks each file against the checksum of the file the
 * software was tested with. The folders and the cameras are chosen in Settings,
 * which this page points to. Where the app was opened as an installed program, the
 * page also says how to quit it.
 */

import { api } from '../api.js';
import { confirmation, h, loading, notice, replace } from '../dom.js';
import { link } from '../router.js';

/** @typedef {import('../types.js').Models} Models */

/** How often the page polls the progress of a download. */
const POLL_MS = 500;

function section(title, ...content) {
  return h('section', { class: 'card' }, h('h2', null, title), content);
}

function explain(text) {
  return h('p', { class: 'settings__explain' }, text);
}

function found(ok, yes, no) {
  return h('span', { class: ok ? 'check check--ok' : 'check check--problem' }, ok ? yes : no);
}

/**
 * @param {HTMLElement} container
 * @param {import('../router.js').Route} route
 * @param {{signal: AbortSignal, setCrumbs: Function}} context
 */
export function mount(container, route, { signal, setCrumbs }) {
  setCrumbs([{ label: 'Set up' }]);
  const page = h('div', { class: 'page page--narrow setup' });
  replace(container, page);
  replace(page, loading('Loading…'));

  /** @type {Models} */
  let models;
  /** @type {import('../types.js').System} */
  let system;
  let timer = null;
  let folder = '';
  // While the server copies and checks the files, which takes seconds from a USB stick.
  let copying = false;
  const copied = confirmation();
  // The server's reason for refusing, shown next to the button that was pressed.
  const refused = h('p', { class: 'banner banner--problem', role: 'alert', hidden: true });

  async function load() {
    try {
      [models, system] = await Promise.all([api.models(signal), api.system(signal)]);
      render();
      if (models.download.state === 'running') follow();
    } catch (error) {
      if (signal.aborted) return;
      replace(page, notice('This page could not be loaded', error.message));
    }
  }

  /** Poll the progress of the download until it finishes. */
  function follow() {
    clearTimeout(timer);
    timer = setTimeout(async () => {
      try {
        models = await api.models(signal);
      } catch (error) {
        if (signal.aborted) return;
        refused.textContent = error.message;
        refused.hidden = false;
        return;
      }
      render();
      if (models.download.state === 'running') follow();
    }, POLL_MS);
  }

  async function download() {
    refused.hidden = true;
    try {
      models = await api.downloadModels();
      render();
      follow();
    } catch (error) {
      if (signal.aborted) return;
      refused.textContent = error.message;
      refused.hidden = false;
    }
  }

  async function copy(event) {
    event.preventDefault();
    if (copying) return;
    refused.hidden = true;
    copying = true;
    render();
    try {
      models = await api.copyModels(folder.trim());
      copying = false;
      render();
      copied.show('Copied');
    } catch (error) {
      copying = false;
      if (signal.aborted) return;
      render();
      refused.textContent = `Not copied. ${error.message}`;
      refused.hidden = false;
      copied.element.textContent = '';
    }
  }

  function downloadState() {
    const state = models.download;
    if (state.state === 'running') {
      return h('div', { class: 'setup__progress', role: 'status' },
        h('progress', { class: 'progress', max: 1, value: state.fraction, 'aria-label': 'Download of the model files' }),
        h('span', null, state.file ? `Downloading ${state.file} (file ${state.index} of ${state.count}), ${Math.round(100 * state.fraction)}%`
          : 'Starting the download…'));
    }
    if (state.state === 'failed') {
      return h('div', { class: 'banner banner--problem', role: 'alert' },
        h('p', null, 'Not every file could be downloaded:'), h('ul', { class: 'banner__list' }, state.problems.map((text) => h('li', null, text))));
    }
    return null;
  }

  function modelFiles() {
    const ready = models.missing.length === 0;
    const running = models.download.state === 'running' || copying;
    const megabytes = Math.round(models.files.filter((file) => !file.present).reduce((sum, file) => sum + file.megabytes, 0));
    return section('1. Hand model files',
      explain('The app finds hands in the pictures with two hand models. Their files come from their publishers and are fetched '
        + 'once; this is the only time the app uses the internet. Each file is checked against the file the software was tested with.'),
      h('p', { class: 'setup__models' }, found(ready, 'All model files are on this computer.',
        `${models.missing.length === 1 ? 'One file is' : `${models.missing.length} files are`} still missing.`)),
      !ready && h('p', null,
        h('button', { class: 'button button--primary', type: 'button', disabled: running, onclick: download },
          `Download the model files (${megabytes} MB)`)),
      downloadState(),
      !ready && h('form', { class: 'field', onsubmit: copy },
        h('label', { for: 'models-source' }, 'No internet on this computer? Copy the files from a folder'),
        explain('On a computer where the app is set up, copy its model files folder (shown in Settings under “Model files folder”) to a '
          + 'USB stick, then type where that folder is on this computer, for example /Volumes/USB/models on a Mac or E:\\models on Windows.'),
        h('div', { class: 'field__row' },
          h('input', { id: 'models-source', class: 'input input--wide', type: 'text', spellcheck: false, value: folder,
            placeholder: 'Full path of the folder', oninput: (event) => { folder = event.target.value; } }),
          h('button', { class: 'button', type: 'submit', disabled: running }, 'Copy from this folder')),
        copying && h('p', { class: 'muted', role: 'status' }, 'Copying and checking the files…')),
      ready && copied.element,
      h('details', { class: 'disclosure' },
        h('summary', null, 'Who publishes these files, and on what terms'),
        h('div', { class: 'disclosure__body' }, h('ul', null, models.files.map((file) => h('li', null, file.terms))))),
      h('p', { class: 'muted' }, 'Kept in ', h('code', null, models.folder)));
  }

  function recordings() {
    const folders = system.data_folders;
    return section('2. Where the recordings are',
      explain('Tell the app which folder holds the recordings (one folder per patient). '
        + 'The app only reads that folder; results go to the results folder, also chosen in Settings.'),
      folders.length === 0
        ? h('p', null, found(false, '', 'No folder has been added yet.'))
        : h('ul', { class: 'settings__folders' }, folders.map((entry) => h('li', null, h('code', null, entry.path),
          found(entry.exists, 'found', 'not found; if it is on an external drive, plug it in')))),
      h('p', { class: 'muted' }, 'Results are kept in ', h('code', null, system.library.path)),
      h('p', null, h('a', { class: 'button', href: link.settings() }, 'Open Settings')));
  }

  function quitting() {
    return section('Quitting the app',
      explain('The app runs on this computer until you quit it, even when this browser tab is closed. To quit, press Quit at the top '
        + 'of this page. On a Mac you can also right-click its icon in the Dock and choose Quit; on Windows, click its icon next to '
        + 'the clock and choose Quit. To open it again, open Dexterity Assessment from Applications (Mac) or the Start menu (Windows).'));
  }

  function render() {
    replace(page,
      h('div', { class: 'page__head' }, h('h1', null, 'Set up')),
      h('p', null, 'Two things are needed before the first analysis.'),
      refused,
      modelFiles(),
      recordings(),
      system.can_quit && quitting(),
      h('p', null, h('a', { class: 'button', href: link.patients() }, 'Go to the patient list')));
  }

  load();
  return () => clearTimeout(timer);
}
