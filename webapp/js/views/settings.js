/**
 * Settings: everything that depends on the clinic, the room or the cameras.
 *
 * The page edits a copy of the server's settings and sends the whole copy back
 * when "Save settings" is pressed. Next to each setting it shows what the server
 * found (does the folder exist, are the model files there), so a wrong path is
 * noticed here and not later as a failed analysis.
 */

import { api } from '../api.js';
import { confirmation, h, loading, notice, replace } from '../dom.js';
import { naturalCompare, plural } from '../format.js';
import { link } from '../router.js';

/** @typedef {import('../types.js').Settings} Settings */
/** @typedef {import('../types.js').System} System */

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
  setCrumbs([{ label: 'Settings' }]);
  const page = h('div', { class: 'page page--narrow' });
  replace(container, page);
  replace(page, loading('Loading the settings…'));

  /** @type {Settings} */
  let draft;
  /** @type {System} */
  let system;
  /** Data folders as last saved, to tell which rows the server has already checked. */
  let savedFolders = [];
  /** Every camera found in the recordings, and any named or chosen as the reference before. */
  let serials = [];
  const saved = confirmation();
  // The server's reason for refusing to save, shown next to the button that was pressed.
  const refused = h('p', { class: 'banner banner--problem', role: 'alert', hidden: true });

  async function load() {
    try {
      [draft, system] = await Promise.all([api.settings(signal), api.system(signal)]);
      savedFolders = [...draft.data_folders];
      serials = [...new Set([...Object.keys(draft.camera_names), ...system.cameras, ...(draft.reference_camera ? [draft.reference_camera] : [])])]
        .sort(naturalCompare);
      render();
    } catch (error) {
      if (signal.aborted) return;
      replace(page, notice('The settings could not be loaded', error.message));
    }
  }

  async function save(event) {
    event.preventDefault();
    refused.hidden = true;
    try {
      // The server checks the settings as a whole and stores nothing if any of them is refused.
      // A camera whose name is left empty has no name.
      const names = Object.entries(draft.camera_names).map(([serial, name]) => [serial, name.trim()]).filter(([, name]) => name);
      await api.saveSettings({ ...draft, reviewer: draft.reviewer.trim(), camera_names: Object.fromEntries(names) });
      await load();
      saved.show('Settings saved');
    } catch (error) {
      if (signal.aborted) return;
      refused.textContent = `Not saved. ${error.message}`;
      refused.hidden = false;
      saved.element.textContent = '';
    }
  }

  function textField(id, label, key) {
    return h('div', { class: 'field' },
      h('label', { for: id }, label),
      h('input', { id, class: 'input input--wide', type: 'text', value: draft[key], spellcheck: false,
        oninput: (event) => { draft[key] = event.target.value; } }));
  }

  function dataFolders() {
    const addFolder = () => {
      const folder = add.value.trim();
      if (folder && !draft.data_folders.includes(folder)) draft.data_folders.push(folder);
      render();
    };
    const add = h('input', { id: 'new-folder', class: 'input input--wide', type: 'text', spellcheck: false,
      placeholder: 'Full path of the folder',
      // Enter in this box adds the folder; without this it would save the whole form.
      onkeydown: (event) => {
        if (event.key !== 'Enter') return;
        event.preventDefault();
        addFolder();
      } });
    return section('Where the recordings are',
      explain('Folders that hold one folder per patient, with that patient’s recordings inside. The app only reads from them; '
        + 'it never changes or adds anything there.'),
      draft.data_folders.length === 0
        ? h('p', { class: 'muted' }, 'No folder has been added yet.')
        : h('ul', { class: 'settings__folders' }, draft.data_folders.map((folder, i) => {
          // The server reports on the folders in the order they were saved.
          const checked = savedFolders.indexOf(folder);
          return h('li', null,
            h('code', null, folder),
            checked < 0
              ? h('span', { class: 'muted' }, 'will be checked when the settings are saved')
              : found(system.data_folders[checked].exists, 'found', 'not found; if it is on an external drive, plug it in'),
            h('button', { class: 'button button--small', type: 'button', 'aria-label': `Remove ${folder}`,
              onclick: () => { draft.data_folders.splice(i, 1); render(); } }, 'Remove'));
        })),
      h('div', { class: 'field' },
        h('label', { for: 'new-folder' }, 'Add a folder'),
        h('div', { class: 'field__row' }, add, h('button', { class: 'button', type: 'button', onclick: addFolder }, 'Add'))));
  }

  function cameras() {
    return section('Cameras',
      explain('The camera positions are measured from every recording, so no particular placement is required. Both should see the '
        + 'whole apparatus and the hand throughout, looking down at it at a slant from directions well apart.'),
      system.settings_notes.map((note) => h('p', { class: 'banner' }, note)),
      serials.length === 0
        ? h('p', { class: 'muted' }, 'No camera has been seen yet. The cameras are listed here once a recording has been found.')
        : [
          h('div', { class: 'field' },
            h('label', { for: 'reference-camera' }, 'Reference camera'),
            h('select', { id: 'reference-camera', class: 'input', onchange: (event) => { draft.reference_camera = event.target.value; } },
              h('option', { value: '', selected: draft.reference_camera === '' }, 'The one whose serial number comes first'),
              serials.map((serial) => h('option', { value: serial, selected: draft.reference_camera === serial }, serial))),
            explain('Positions are measured on the table below this camera, and times follow its clock. Any camera will do. Keep '
              + 'the same one through a visit and from one visit to the next: another choice moves event times and movement '
              + 'measures a little, and recordings analyzed with the earlier choice are then out of date until analyzed again. '
              + 'A recording made without this camera is measured from the one whose serial number comes first.')),
          h('div', { class: 'table-scroll' }, h('table', { class: 'table table--compact' },
            h('thead', null, h('tr', null, h('th', { scope: 'col' }, 'Camera serial number'), h('th', { scope: 'col' }, 'Name (optional)'))),
            h('tbody', null, serials.map((serial) => h('tr', null,
              h('th', { scope: 'row' }, h('label', { for: `name-${serial}` }, serial)),
              h('td', null, h('input', { id: `name-${serial}`, class: 'input', type: 'text', maxlength: 30, spellcheck: false,
                value: draft.camera_names[serial] ?? '', placeholder: 'none',
                oninput: (event) => { draft.camera_names[serial] = event.target.value; } }))))))),
          explain('A short name, such as A or left, is shown in place of the serial number, as in "camera A", on every recording.'),
        ],
      h('div', { class: 'field' },
        h('label', { for: 'marker-line' }, 'Length of the check line on the printed marker board (mm)'),
        h('input', { id: 'marker-line', class: 'input input--number', type: 'number', min: 80, max: 120, step: 0.1,
          value: draft.marker_check_line_mm,
          onchange: (event) => { draft.marker_check_line_mm = Number(event.target.value); } }),
        explain('Only needed with the optional printed marker board. Measure its 100 mm line with a ruler: a printer that shrank '
          + 'the page would otherwise shrink every distance with it.')));
  }

  function testRules() {
    const seconds = (id, label, key, min, max) => h('div', { class: 'field' },
      h('label', { for: id }, label),
      h('div', { class: 'field__row' },
        h('input', { id, class: 'input input--number', type: 'number', min, max, step: 'any', required: true, value: draft[key],
          onchange: (event) => { draft[key] = Number(event.target.value); } }),
        h('span', null, 'seconds')));
    return section('Test rules',
      explain('These rules apply to recordings analyzed from now on; for a recording analyzed earlier, open it and choose '
        + '“Read the test again” under its score.'),
      seconds('bbt-seconds', 'How long the Box and Blocks Test runs', 'bbt_seconds', 10, 600),
      seconds('fdt-time-limit', 'After how long a Functional Dexterity Test is stopped', 'fdt_time_limit_s', 10, 3600));
  }

  function languageModel() {
    const status = system.language_model;
    const models = [...new Set([...status.available, ...(draft.ollama_model ? [draft.ollama_model] : [])])].sort(naturalCompare);
    return section('Local language model (optional)',
      explain('A language model running on this computer through Ollama can write the closing part of a report and answer '
        + 'questions in the chat. It is off unless a model is chosen here. Nothing is sent to another computer.'),
      textField('ollama-url', 'Address of the language model program', 'ollama_url'),
      h('p', null, found(status.reachable, `answers at the saved address, ${plural(status.available.length, 'model')} installed`,
        'nothing answers at the saved address'), status.note && ` ${status.note}`),
      h('div', { class: 'field' },
        h('label', { for: 'ollama-model' }, 'Model'),
        h('select', { id: 'ollama-model', class: 'input', onchange: (event) => { draft.ollama_model = event.target.value; } },
          h('option', { value: '', selected: draft.ollama_model === '' }, 'Off'),
          models.map((name) => h('option', { value: name, selected: draft.ollama_model === name },
            status.available.includes(name) ? name : `${name} (not installed)`)))));
  }

  function render() {
    replace(page,
      h('div', { class: 'page__head' }, h('h1', null, 'Settings')),
      h('form', { onsubmit: save },
        dataFolders(),
        section('Where results are stored',
          explain('The analysis results, the preview videos and everything you enter (notes, marks, corrections) are kept here, '
            + 'one folder per patient.'),
          textField('library-folder', 'Results folder', 'library_folder'),
          h('p', null, found(system.library.writable, 'the saved folder can be written to', 'the saved folder cannot be written to'))),
        section('Hand model files',
          explain('The files the app uses to find hands in a picture. They are fetched once, on the set-up page; that is the '
            + 'only step that uses the internet.'),
          h('p', null, h('a', { href: link.setup() }, 'Open the set-up page')),
          textField('models-folder', 'Model files folder', 'models_folder'),
          h('p', null, found(system.models_missing.length === 0, 'all model files are in the saved folder',
            `missing from the saved folder: ${system.models_missing.join(', ')}`))),
        cameras(),
        testRules(),
        section('Analysis',
          explain('For recordings analyzed from now on.'),
          h('div', { class: 'field' },
            h('label', { for: 'frame-stride' }, 'Analyze every n-th picture'),
            // At most config.MAX_FRAME_STRIDE: the movement measures need the hand's position 24 times a second.
            h('input', { id: 'frame-stride', class: 'input input--number', type: 'number', min: 1, max: 2, step: 1, required: true,
              value: draft.frame_stride, onchange: (event) => { draft.frame_stride = Number(event.target.value); } }),
            explain('1 analyzes every picture the cameras took. 2 analyzes every other one: an analysis takes half the time, but '
              + 'there are fewer pictures around brief events. A camera that records fewer than 48 pictures a second is analyzed '
              + 'picture by picture whatever is set here, as the movement measures need the hand\'s position at least 24 times a second.')),
          h('div', { class: 'field' },
            h('label', { class: 'checkbox' },
              h('input', { type: 'checkbox', checked: draft.use_second_hand_model,
                onchange: (event) => { draft.use_second_hand_model = event.target.checked; } }),
              'Use the second hand model'),
            explain('Finds the hand a second time with an independent method; where the two agree, a position can be trusted more. '
              + 'The analysis takes longer.'))),
        languageModel(),
        section('Reviewer',
          h('div', { class: 'field' },
            h('label', { for: 'reviewer' }, 'Your name'),
            h('input', { id: 'reviewer', class: 'input', type: 'text', maxlength: 80, value: draft.reviewer, autocomplete: 'off',
              oninput: (event) => { draft.reviewer = event.target.value; } }),
            explain('Stored with the corrections and notes you save, so that it is clear who made them.'))),
        refused,
        h('div', { class: 'settings__save' },
          h('button', { class: 'button button--primary', type: 'submit' }, 'Save settings'), saved.element)),
      h('p', { class: 'muted' }, `Version ${system.version}`));
  }

  load();
}
