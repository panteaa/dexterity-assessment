/**
 * The report panel: a note about the recordings in scope, ready to edit, copy,
 * download or print.
 *
 * The findings are sentences the server writes from the results, the same every
 * time. A local language model, when one is set up and the clinician asks for it,
 * writes only the closing part, and the server checks that part; the panel labels
 * what the model wrote and always shows the result of the check. The clinician may
 * edit the text; the server keeps the edited text for this selection and format.
 */

import { confirmation, h, loading, replace } from '../dom.js';
import { formatDateTime, formatNoteDate, formatNoteTime, plural } from '../format.js';
import { display } from '../store.js';
import { tip, tipLines } from '../tip.js';
import { scopeLine, sentenceNode } from './parts.js';
import { FORMATS, settings as readSettings, storeReport, storedFor, storedReports, system, writeReport } from './server.js';

/** @typedef {import('./server.js').Report} Report */
/** @typedef {import('./server.js').Ref} Ref */

const MODEL_TIP = 'The software writes the findings from the results, the same every time. With this on, the language model on this computer '
  + 'writes only the closing part (assessment and plan, or interpretation) from those sentences. Its text is checked against them, and a part '
  + 'that fails the check is replaced by the software’s wording.';

const FORMAT_TIP = 'How the report is laid out. SOAP: subjective, objective, assessment, plan. DAP: data, assessment, plan. '
  + 'Narrative: paragraphs by recording. Bullets: one finding to a line. The findings are the same in each.';

const ROM_TIP = 'Adds the range of motion of each joint, recording by recording, to the findings. A report on one recording always has '
  + 'it; with several recordings it is left out unless this is on, because it makes the report long.';

const CHECK_TIP = 'What the language model writes is checked before it is shown: every number must be one of the findings’ numbers, and no '
  + 'diagnosis, treatment, forecast, reference value or cause may be added. A sentence that nothing in the findings supports is removed, and the '
  + 'line says how many were. A part that fails is replaced by the software’s wording. Skipped means no model wrote any part.';

/** The result of the check in a word or two; the server's own sentences follow it. */
const CHECK_WORDS = { passed: 'Check passed', flags: 'Check: wording replaced', skipped: 'Check skipped' };

/** "Passed" is shown only when the model's text was kept whole; a text that lost sentences says how many. */
function checkText(check) {
  if (check.status === 'removed') {
    const count = check.removed ?? 1;
    return `Checked: ${count} ${count === 1 ? 'sentence' : 'sentences'} removed`;
  }
  return CHECK_WORDS[check.status] ?? 'Check';
}

function formatName(format) {
  return FORMATS.find(([key]) => key === format)?.[1] ?? format;
}

/** The body of a generated report as plain text: what the clinician edits, and what is copied. */
function bodyText(report) {
  const cell = (value) => (value === null ? '' : String(value));
  const parts = report.sections.filter((section) => section.sentences.length > 0).map((section) => [
    section.title + (section.source === 'model' ? ' (written by the language model)' : ''),
    ...section.sentences.map((sentence) => sentence.text)]);
  for (const table of report.tables ?? []) parts.push([table.title, table.columns.join(' | '), ...table.rows.map((row) => row.map(cell).join(' | '))]);
  return parts.map((lines) => lines.join('\n')).join('\n\n');
}

/**
 * @param {object} options
 * @param {string} options.patient
 * @param {() => string[]} options.recordings  The recordings in scope, as they are now.
 * @param {(ref: Ref) => void} [options.onRef]  A time or a measure of a sentence was selected.
 * @param {AbortSignal} options.signal
 * @param {boolean} [options.showScope]  Show how many recordings are in scope; off where the page already shows it.
 * @param {boolean} [options.printsPage]  The panel is what its page prints: the browser's own Print prints the report.
 * @param {HTMLElement[]} [options.wayBack]  Links shown with a refusal about the state of a recording (409): where to go to change it.
 * @returns {{element: HTMLElement, refresh: () => void}}
 */
export function createReportPanel({ patient, recordings, onRef = () => {}, signal, showScope = true, printsPage = false, wayBack = [] }) {
  let format = FORMATS.some(([key]) => key === display.get().reportFormat) ? display.get().reportFormat : 'narrative';
  /** The language model the server would use, or '' when none is set up and answering. */
  let model = '';
  let reviewer = '';
  /** @type {Report|null} */
  let report = null;
  /** The clinician's edited reports as the server holds them; null when it cannot store any. */
  let stored = {};
  /** Edits made while the server cannot store them, kept until the page is closed. */
  const unstored = new Map();
  /** The selection the panel shows or is writing a report for, as one string. */
  let shownFor = null;
  let request = 0;
  let editing = false;
  let ready = false;

  const key = (ids) => [...ids].sort().join('\n');
  const edit = () => {
    const ids = recordings();
    return stored === null ? unstored.get(`${key(ids)}\n${format}`) : storedFor(stored, ids, format);
  };

  const said = confirmation();
  const scope = h('div');
  const body = h('div', { class: 'assistant-report__body', 'aria-live': 'polite' });
  const formatSelect = tip(h('select', { id: 'assistant-format', class: 'input', onchange: (event) => {
    format = event.target.value;
    display.set({ reportFormat: format });
    write(false);
  } }, FORMATS.map(([value, text]) => h('option', { value, selected: value === format }, text))), FORMAT_TIP);
  const modelBox = h('input', { type: 'checkbox', onchange: () => write(false) });
  const modelChoice = tip(h('label', { class: 'checkbox assistant-report__model', hidden: true }, modelBox, 'Use the local language model'), MODEL_TIP);
  // Offered only for several recordings: a report on one recording always includes the range of motion.
  const romBox = h('input', { type: 'checkbox', checked: display.get().reportRom === true, onchange: () => {
    display.set({ reportRom: romBox.checked });
    write(false);
  } });
  const romChoice = tip(h('label', { class: 'checkbox assistant-report__rom', hidden: true }, romBox, 'Include range of motion'), ROM_TIP);
  const generate = h('button', { class: 'button button--primary', type: 'button', onclick: () => write(true) }, 'Generate');
  const tools = h('div', { class: 'assistant__tools' });
  const element = h('section', { class: 'assistant assistant-report' },
    scope,
    h('div', { class: 'assistant__bar' },
      h('label', { class: 'visually-hidden', for: 'assistant-format' }, 'Format'), formatSelect, generate, modelChoice, romChoice, tools),
    body);

  const signature = () => `Signed: ${reviewer || '________________'}    Date: ${formatNoteDate(report.generated)}`;
  const written = () => `Written ${formatNoteTime(report.generated)} from ${plural(report.recordings.length, 'recording')} · ${formatName(report.format ?? format)}`;

  /** The whole report as plain text, for pasting into another program or saving as a file. */
  function plainText() {
    const mine = edit();
    const check = mine ? 'Edited by the clinician; the edited text was not checked by the software.'
      : [`${checkText(report.check)}.`, ...report.check.items].join('\n');
    return [`Dexterity test results: ${report.patient}`, written(), '', mine ? mine.text.trim() : bodyText(report), '', check, '', signature(), '',
      report.notice].join('\n');
  }

  async function copy() {
    try {
      await navigator.clipboard.writeText(plainText());
      said.show('Copied');
    } catch {
      said.show('The browser did not allow copying. Download the text instead.', true);
    }
  }

  function download() {
    const address = URL.createObjectURL(new Blob([plainText()], { type: 'text/plain' }));
    const name = `Dexterity report ${report.patient} ${report.generated.slice(0, 10)} ${formatName(format)}.txt`.replace(/[\\/:*?"<>|]/g, '-');
    const anchor = h('a', { href: address, download: name });
    document.body.append(anchor);
    anchor.click();
    anchor.remove();
    URL.revokeObjectURL(address);
  }

  // Printing: only the report is printed, wherever the panel is on the page. A copy of it
  // is put at the top of the document while the page prints, and the stylesheet hides
  // everything else.
  let paperCopy = null;
  function beforePrint() {
    const paper = body.querySelector('.assistant-report__paper');
    if (!paper || paperCopy || !element.isConnected || element.closest('[hidden]')) return;
    paperCopy = h('div', { class: 'assistant-print' }, paper.cloneNode(true));
    document.body.append(paperCopy);
    document.documentElement.classList.add('assistant-printing');
  }
  function afterPrint() {
    paperCopy?.remove();
    paperCopy = null;
    document.documentElement.classList.remove('assistant-printing');
  }
  function print() {
    beforePrint();
    window.print();
  }
  window.addEventListener('afterprint', afterPrint, { signal });
  if (printsPage) window.addEventListener('beforeprint', beforePrint, { signal });
  signal.addEventListener('abort', afterPrint);

  async function save(text) {
    const ids = recordings();
    try {
      if (stored === null) {
        if (text.trim()) unstored.set(`${key(ids)}\n${format}`, { text, updated: null, reviewer });
        else unstored.delete(`${key(ids)}\n${format}`);
      } else {
        stored = await storeReport(patient, ids, format, text, reviewer);
      }
    } catch (error) {
      said.show(`Not saved. ${error.message}`, true);
      return false;
    }
    return true;
  }

  function renderTools() {
    const mine = edit();
    generate.textContent = report ? 'Generate again' : 'Generate';
    generate.classList.toggle('button--primary', !report);
    tip(generate, mine ? 'Writes the report anew from the results. Your edited text for these recordings and this format is then removed.'
      : 'Writes the report anew from the results as they are now.');
    replace(tools, report && !editing && [
      said.element,
      tip(h('button', { class: 'button button--small', type: 'button', onclick: () => {
        editing = true;
        render();
      } }, 'Edit'), 'Change the text yourself. Your version is kept for these recordings and this format.'),
      tip(h('button', { class: 'button button--small', type: 'button', onclick: copy }, 'Copy'), 'Copy the report as plain text, to paste into another program.'),
      tip(h('button', { class: 'button button--small', type: 'button', onclick: download }, 'Download'), 'Save the report as a text file (.txt).'),
      tip(h('button', { class: 'button button--small', type: 'button', onclick: print }, 'Print'), 'Print the report alone, with a line to sign.'),
    ]);
  }

  function editor() {
    const mine = edit();
    const box = h('textarea', { id: 'assistant-report-text', class: 'input input--wide assistant-report__editor', rows: 18, maxlength: 20000,
      value: mine ? mine.text : bodyText(report) });
    const done = () => {
      editing = false;
      render();
    };
    return h('div', { class: 'assistant-report__editing' },
      h('label', { class: 'visually-hidden', for: 'assistant-report-text' }, 'The text of the report'),
      box,
      h('div', { class: 'assistant__bar' },
        h('button', { class: 'button button--primary', type: 'button', onclick: async () => {
          if (await save(box.value)) {
            done();
            said.show(stored === null ? 'Kept until this page is closed: this server cannot store edited reports.' : 'Saved');
          }
        } }, 'Save'),
        h('button', { class: 'button', type: 'button', onclick: done }, 'Cancel'),
        said.element));
  }

  function paper() {
    const mine = edit();
    const whenOf = (id) => report.recordings.find((recording) => recording.id === id)?.when;
    const sentence = (said) => [sentenceNode(said, onRef, whenOf), ' '];
    /** The sentences of a paragraph, grouped into runs about the same recordings; each run is shown as its own paragraph. */
    const runs = (sentences) => {
      const about = (said) => (said.refs ?? []).map((ref) => ref.recording).sort().join('\n');
      const out = [];
      for (const said of sentences) {
        if (out.length > 0 && about(out[out.length - 1][0]) === about(said)) out[out.length - 1].push(said);
        else out.push([said]);
      }
      return out;
    };
    const sections = report.sections.filter((section) => section.sentences.length > 0).map((section) => h('section', {
      class: 'assistant-report__section', dataset: { source: section.source } },
    h('h3', null, section.title,
      section.source === 'model' && h('span', { class: 'tag assistant-report__by' }, `Written by the language model${report.model ? ` ${report.model}` : ''}`)),
    // The model's text is shown as prose. The software's text is one short statement per line, so that each can
    // be found at a glance and checked against the recording on its own.
    section.source === 'model' && section.layout === 'paragraph'
      ? runs(section.sentences).map((run) => h('p', { class: 'assistant-report__paragraph' }, run.map(sentence)))
      : h('ul', { class: 'assistant-report__sentences' }, section.sentences.map((said) => h('li', { dataset: said.role ? { role: said.role } : {} }, sentence(said))))));
    const tables = (report.tables ?? []).map((table) => h('div', { class: 'table-scroll' }, h('table', { class: 'table table--compact assistant-report__table' },
      h('caption', null, table.title),
      h('thead', null, h('tr', null, table.columns.map((column) => h('th', { scope: 'col' }, column)))),
      h('tbody', null, table.rows.map((row) => h('tr', null, row.map((value) => h('td', null, value))))))));
    // Problems the check found are shown in full. Otherwise only its first sentence is shown (who wrote the closing
    // part), and how the check works is in the hover help of the verdict; the copied text has every sentence.
    const found = report.check.items;
    const told = report.check.status === 'flags' ? found.length : report.check.status === 'removed' ? 2 : 1;
    const check = mine
      ? h('p', { class: 'assistant-report__check', dataset: { status: 'edited' } }, 'Edited text: the software has not checked your wording.')
      : h('p', { class: 'assistant-report__check', dataset: { status: report.check.status } },
        tip(h('span', { class: 'assistant-report__verdict term', tabindex: 0 }, checkText(report.check)), tipLines(CHECK_TIP, found.slice(told))),
        found.slice(0, told).map((item) => [' ', h('span', { class: 'assistant-report__found' }, item)]));
    return h('article', { class: 'assistant-report__paper' },
      h('h2', { class: 'assistant-report__title' }, `Dexterity test results: ${report.patient}`),
      h('p', { class: 'assistant-report__meta' }, written(),
        mine && [' ', h('span', { class: 'tag assistant-report__edited' }, 'Edited by you')],
        mine?.updated && h('span', { class: 'no-print' }, ` · saved ${formatDateTime(mine.updated)}`)),
      mine ? h('div', { class: 'assistant-report__own' }, mine.text.trim()) : [sections, tables],
      check,
      h('p', { class: 'assistant-report__signature' }, signature()),
      !reviewer && h('p', { class: 'assistant__quiet no-print' }, 'No name is set to sign with. ', h('a', { href: '#/settings' }, 'Settings')),
      h('p', { class: 'assistant-report__notice' }, report.notice));
  }

  function render() {
    if (showScope) replace(scope, scopeLine(recordings().length));
    renderTools();
    formatSelect.disabled = modelBox.disabled = romBox.disabled = editing;
    romChoice.hidden = recordings().length < 2;
    generate.disabled = editing || recordings().length === 0;
    if (report) replace(body, editing ? editor() : paper());
  }

  /**
   * Write the report for the scope as it is now.
   * @param {boolean} asked  The clinician pressed Generate: an edited text is discarded, after confirming.
   */
  async function write(asked) {
    const ids = recordings();
    shownFor = key(ids);
    editing = false;
    if (ids.length === 0) {
      request += 1;
      report = null;
      render();
      replace(body, h('p', { class: 'assistant__empty' }, 'No recording is in scope. Select one or more recordings that are analyzed and up to date.'));
      return;
    }
    if (asked && edit()) {
      if (!window.confirm('Generating again removes your edited text for these recordings and this format. Go on?')) return;
      if (!await save('')) return;
    }
    const mine = ++request;
    const prose = Boolean(model) && modelBox.checked;
    generate.disabled = true;
    generate.textContent = prose ? 'The language model is writing…' : 'Writing…';
    // The tip describes pressing the button, which is not possible now, and it would cover the tools.
    tip(generate, null);
    if (!report) replace(body, loading('Writing the report…'));
    try {
      const answer = await writeReport(patient, ids, format, prose, signal, ids.length > 1 ? romBox.checked : null);
      if (mine !== request) return;
      report = answer;
      render();
    } catch (error) {
      if (signal.aborted || mine !== request) return;
      report = null;
      render();
      // The server's message names the recording that blocks the report and says what to do about it.
      replace(body, h('div', { class: 'state assistant__refused' },
        h('h2', { class: 'state__title' }, 'The report could not be written'),
        h('p', null, error.message),
        error.status === 409 && wayBack.length > 0 && h('p', { class: 'state__actions' }, wayBack)));
    }
  }

  replace(body, loading('Writing the report…'));
  Promise.all([system(signal), readSettings(signal), storedReports(patient, signal)]).then(([about, set, reports]) => {
    model = about.language_model.reachable ? about.language_model.configured : '';
    modelChoice.hidden = !model;
    reviewer = set.reviewer ?? '';
    stored = reports;
    ready = true;
    write(false);
  }).catch((error) => {
    if (signal.aborted) return;
    replace(body, h('div', { class: 'state assistant__refused' }, h('h2', { class: 'state__title' }, 'The report could not be written'), h('p', null, error.message)));
  });

  return {
    element,
    /** The scope may have changed: write the report for it, unless it is the one shown. */
    refresh() {
      if (ready && key(recordings()) !== shownFor) write(false);
    },
  };
}
