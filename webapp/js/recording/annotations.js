/**
 * The clinician's own record of a recording: the moments and spans they marked, with
 * a kind and a few words each; their note; and whether the recording takes part in
 * comparisons.
 *
 * A mark is made at the playhead: with the buttons here, with M from anywhere on
 * the page, or, in the keyboard marking mode, with one key per kind while the
 * recording plays. What is entered is stored with the recording on the server
 * (review.js); the keys of the marking mode are a display preference.
 */

import { confirmation, h, replace } from '../dom.js';
import { formatSeconds } from '../format.js';
import { link } from '../router.js';
import { display } from '../store.js';
import { tip } from '../tip.js';

/** @typedef {import('../types.js').Review} Review */

/** The server's limits (docs/api.md, "Clinician review"). */
const LABEL_CHARACTERS = 200;
const KIND_CHARACTERS = 30;
const MOST_MARKS = 500;
/** The most keys the marking mode can have: the digits 1 to 9. */
const MOST_KEYS = 9;

const roundTime = (t) => Math.round(t * 1000) / 1000;

/** The time of a mark as text: a moment, or a span from one moment to another. */
export function markSpan(mark) {
  return mark.t_end != null ? `${formatSeconds(mark.t)} to ${formatSeconds(mark.t_end)}` : formatSeconds(mark.t);
}

/** A mark as the server stores it: the end and the kind are left out where there is none. */
function markOf({ t, t_end: end, label, kind }) {
  return { t, ...(end != null ? { t_end: end } : {}), label: label ?? '', ...(kind ? { kind } : {}) };
}

/**
 * @param {object} options
 * @param {string} options.patient
 * @param {string} options.recording
 * @param {() => Review} options.getReview
 * @param {(patch: Partial<Review>) => void} options.onReview  The clinician entered something.
 * @param {(t: number) => void} options.onJump                 Go to a marked moment.
 * @param {() => number} options.getTime                       Where the playhead is.
 * @param {string} options.reviewer                            The name stored with what is entered; '' when none is set.
 * @param {(text: string) => void} options.onNote              The note in the box changed (it is stored when the box is left).
 * @param {AbortSignal} options.signal
 */
export function createAnnotations({ patient, recording, getReview, onReview, onJump, getTime, reviewer, onNote, signal }) {
  const saved = confirmation();
  const said = confirmation();
  /** The marks made on this page, newest last, for Z to take back. */
  const made = [];
  /** Where a span was started and not yet ended. */
  let spanFrom = null;
  let marking = false;
  let editingKeys = false;

  const kinds = () => display.get().markKeys.map((entry) => entry.label).filter(Boolean);

  // ---- note and exclusion ----------------------------------------------------
  const storeNote = () => { if (note.value !== getReview().note) onReview({ note: note.value }); };
  const note = h('textarea', { id: 'note', class: 'input input--wide', rows: 6, maxlength: 5000, value: getReview().note,
    onblur: storeNote, oninput: () => onNote(note.value) });
  // Closing the page does not take the focus out of the box, so the note is stored at that moment too.
  window.addEventListener('pagehide', storeNote);
  const exclude = h('input', { type: 'checkbox', checked: getReview().excluded, onchange: () => onReview({ excluded: exclude.checked }) });

  // ---- marks -----------------------------------------------------------------
  const markList = h('div', { class: 'marks-list' });
  const spanTools = h('div', { class: 'annotations__tools' });
  const keyLegend = h('div', { class: 'markkeys' });
  const exports = h('div', { class: 'annotations__exports', hidden: true });

  function changeMarks(marks) {
    onReview({ marks });
    renderMarks();
  }

  /** Add a mark and say so; the newest can be taken back with Z in the marking mode. */
  function addMark(mark) {
    if (getReview().marks.length >= MOST_MARKS) {
      said.show(`A recording holds at most ${MOST_MARKS} marks.`, true);
      return;
    }
    const added = markOf(mark);
    made.push(added);
    changeMarks([...getReview().marks, added]);
    said.show(`Marked ${markSpan(added)}${added.kind ? `: ${added.kind}` : ''}.`);
  }

  function undo() {
    const marks = getReview().marks;
    let last = made.pop();
    // A mark that was deleted by hand since then is skipped.
    while (last && !marks.includes(last)) last = made.pop();
    if (!last) {
      said.show('No mark made on this page is left to take back.');
      return;
    }
    changeMarks(marks.filter((mark) => mark !== last));
    said.show(`Took back the mark at ${markSpan(last)}.`);
  }

  /** One row of the list: when, the kind, the label in a box that can be typed in, and Delete. */
  function markRow(shown) {
    // The mark as currently stored in the review; a new object each time it is edited.
    let mark = shown;
    const at = markSpan(mark);
    const edit = (patch) => {
      const edited = markOf({ ...mark, ...patch });
      const at = made.indexOf(mark);
      if (at >= 0) made[at] = edited;
      // The list is not redrawn, so that the focus can move on to the next box.
      onReview({ marks: getReview().marks.map((m) => (m === mark ? edited : m)) });
      mark = edited;
    };
    return h('li', { class: 'marks__row' },
      tip(h('button', { class: 'link marks__time', type: 'button', onclick: () => onJump(mark.t) }, at), 'Go to this moment.'),
      h('input', { class: 'input input--small marks__kind', type: 'text', maxlength: KIND_CHARACTERS, autocomplete: 'off', list: 'mark-kinds',
        value: mark.kind ?? '', placeholder: 'Kind', 'aria-label': `Kind of the mark at ${at}`,
        onchange: (event) => {
          edit({ kind: event.target.value.trim() });
          event.target.value = mark.kind ?? '';
        } }),
      h('input', { class: 'input input--small marks__label', type: 'text', maxlength: LABEL_CHARACTERS, autocomplete: 'off', value: mark.label,
        placeholder: 'A few words', 'aria-label': `Label of the mark at ${at}`,
        onchange: (event) => {
          edit({ label: event.target.value.trim() });
          event.target.value = mark.label;
        } }),
      h('button', { class: 'button button--small', type: 'button', 'aria-label': `Delete the mark at ${at}`,
        onclick: () => changeMarks(getReview().marks.filter((m) => m !== mark)) }, 'Delete'));
  }

  function renderMarks() {
    const marks = [...getReview().marks].sort((a, b) => a.t - b.t);
    replace(markList, marks.length > 0
      ? h('ul', { class: 'marks' }, marks.map(markRow))
      : h('p', { class: 'muted' }, 'No marks yet. Mark a moment or a span at the playhead; marks show on the timeline.'));
    exports.classList.toggle('is-empty', marks.length === 0);
  }

  function renderSpanTools() {
    const button = (text, help, onclick, primary = false) => tip(h('button', { class: primary ? 'button button--small button--primary' : 'button button--small',
      type: 'button', onclick }, text), help);
    replace(spanTools,
      button('Mark this moment', 'Add a mark at the playhead. Key: M (asks for a few words first).', () => addMark({ t: roundTime(getTime()), label: '' })),
      spanFrom === null
        ? button('Start a span', 'Start a marked span at the playhead; end it when the playhead is where it ends.', () => {
          spanFrom = roundTime(getTime());
          renderSpanTools();
          spanTools.querySelector('.button--primary').focus();
        })
        : [button('End the span', `End the span that starts at ${formatSeconds(spanFrom)} where the playhead is now.`, endSpan, true),
          button('Cancel the span', 'Forget the span that was started.', () => {
            spanFrom = null;
            renderSpanTools();
          }),
          h('span', { class: 'muted' }, `From ${formatSeconds(spanFrom)}…`)]);
  }

  function endSpan() {
    const here = roundTime(getTime());
    const [from, to] = [Math.min(spanFrom, here), Math.max(spanFrom, here)];
    spanFrom = null;
    renderSpanTools();
    // A span that ends where it starts is a moment.
    addMark(to > from ? { t: from, t_end: to, label: '' } : { t: from, label: '' });
  }

  // ---- keyboard marking ------------------------------------------------------

  function renderKeys() {
    const keys = display.get().markKeys;
    if (editingKeys) {
      const rows = keys.map((entry, i) => h('div', { class: 'markkeys__edit' },
        h('kbd', null, entry.key),
        h('input', { class: 'input input--small', type: 'text', maxlength: KIND_CHARACTERS, value: entry.label, 'aria-label': `What key ${entry.key} marks`,
          onchange: (event) => display.set({ markKeys: display.get().markKeys.map((one, at) => (at === i ? { ...one, label: event.target.value.trim() } : one)) }) }),
        h('button', { class: 'button button--small', type: 'button', 'aria-label': `Remove key ${entry.key}`,
          onclick: () => {
            // The keys left are numbered again from 1.
            display.set({ markKeys: display.get().markKeys.filter((one, at) => at !== i).map((one, at) => ({ ...one, key: String(at + 1) })) });
            renderKeys();
          } }, 'Remove')));
      replace(keyLegend, rows,
        h('div', { class: 'annotations__tools' },
          keys.length < MOST_KEYS && h('button', { class: 'button button--small', type: 'button',
            onclick: () => {
              display.set({ markKeys: [...display.get().markKeys, { key: String(display.get().markKeys.length + 1), label: '' }] });
              renderKeys();
              [...keyLegend.querySelectorAll('input')].pop().focus();
            } }, 'Add a key'),
          h('button', { class: 'button button--small button--primary', type: 'button',
            onclick: () => {
              // A key left without a word marks nothing, and is dropped.
              display.set({ markKeys: display.get().markKeys.filter((one) => one.label).map((one, at) => ({ ...one, key: String(at + 1) })) });
              editingKeys = false;
              renderKeys();
              keyLegend.querySelector('button').focus();
            } }, 'Done')));
      return;
    }
    replace(keyLegend,
      tip(h('button', { class: 'chip', type: 'button', 'aria-pressed': String(marking),
        onclick: () => {
          marking = !marking;
          renderKeys();
          keyLegend.querySelector('button').focus();
          said.show(marking ? 'Keyboard marking is on.' : 'Keyboard marking is off.');
        } }, 'Keyboard marking'),
      'While this is on, each key below marks the moment at the playhead with its kind, even while the recording plays. Z takes back the last mark.'),
      h('span', { class: marking ? 'markkeys__keys' : 'markkeys__keys markkeys__keys--off' },
        keys.map((entry) => h('span', { class: 'markkeys__key' }, h('kbd', null, entry.key), entry.label)),
        h('span', { class: 'markkeys__key' }, h('kbd', null, 'Z'), 'Undo')),
      tip(h('button', { class: 'link', type: 'button', onclick: () => {
        editingKeys = true;
        renderKeys();
        keyLegend.querySelector('input')?.focus();
      } }, 'Edit keys'), 'Change what each key marks, or add and remove keys. The keys are remembered on this computer.'));
  }

  // ---- the dialog M opens ------------------------------------------------------
  const label = h('input', { id: 'mark-label', class: 'input input--wide', type: 'text', maxlength: LABEL_CHARACTERS, autocomplete: 'off' });
  const kind = h('input', { id: 'mark-kind', class: 'input input--wide', type: 'text', maxlength: KIND_CHARACTERS, autocomplete: 'off', list: 'mark-kinds' });
  const markTime = h('span');
  let markAt = 0;
  const dialog = h('dialog', { class: 'dialog', 'aria-labelledby': 'mark-title' },
    h('form', { method: 'dialog', onsubmit: () => addMark({ t: markAt, label: label.value.trim(), kind: kind.value.trim() }) },
      h('h2', { id: 'mark-title' }, 'Mark this moment'),
      h('div', { class: 'field' },
        h('label', { for: 'mark-label' }, 'A few words about what happens at ', markTime),
        label),
      h('div', { class: 'field' }, h('label', { for: 'mark-kind' }, 'Kind (optional)'), kind),
      h('div', { class: 'dialog__actions' },
        h('button', { class: 'button', type: 'button', onclick: () => dialog.close() }, 'Cancel'),
        h('button', { class: 'button button--primary', type: 'submit' }, 'Add mark'))));
  const kindList = h('datalist', { id: 'mark-kinds' });
  const renderKinds = () => replace(kindList, kinds().map((name) => h('option', { value: name })));

  function askMark() {
    markAt = roundTime(getTime());
    markTime.textContent = formatSeconds(markAt);
    label.value = '';
    kind.value = '';
    dialog.showModal();
  }

  // ---- export ------------------------------------------------------------------
  // Offered only when the server has the export: an older server answers 404, and the buttons are not shown.
  const exportUrl = (format) => `/api/recordings/${encodeURIComponent(patient)}/${encodeURIComponent(recording)}/marks.${format}`;
  fetch(exportUrl('json'), { signal }).then((answer) => {
    if (!answer.ok) return;
    const button = (format, name) => tip(h('a', { class: 'button button--small', href: exportUrl(format), download: '' }, name),
      `Download your marks with the software's events as a ${name} file. What you typed last is in it once it shows as saved.`);
    replace(exports, h('span', { class: 'muted' }, 'Export marks and events:'), button('json', 'JSON'), button('csv', 'CSV'));
    exports.hidden = false;
  }, () => {});

  const element = h('div', { class: 'annotations' },
    h('section', { class: 'annotations__marks' },
      h('h2', null, 'Marks'),
      spanTools, keyLegend, h('p', { class: 'annotations__said' }, said.element),
      markList, exports),
    h('section', { class: 'annotations__note' },
      h('h2', null, h('label', { for: 'note' }, 'Clinician\'s note for this recording')),
      note,
      h('p', { class: 'muted annotations__saved' }, 'Saved when you leave the box. ', saved.element),
      !reviewer && h('p', { class: 'muted' }, 'No reviewer name is set. ', h('a', { href: link.settings() }, 'Set it in Settings'), '.'),
      tip(h('label', { class: 'checkbox annotations__exclude' }, exclude, 'Leave this recording out of comparisons'),
        'The patient\'s charts, comparisons and reports skip a recording that is left out, for example one that was interrupted.')),
    kindList, dialog);

  const stopListening = display.subscribe(() => {
    renderKinds();
    if (!editingKeys) renderKeys();
  });
  renderMarks();
  renderSpanTools();
  renderKeys();
  renderKinds();

  return {
    element,
    askMark,
    /** The note currently in the box, stored or not. */
    noteText: () => note.value,
    /** Tell the clinician whether what they entered has reached the server. */
    confirm: (text, failed) => saved.show(text, failed),
    /**
     * A key was pressed outside any box. In the marking mode a key of the legend marks
     * the playhead with its kind, and Z takes the last mark back.
     * @param {KeyboardEvent} event
     * @returns {boolean} Whether the key was one of the marking mode's.
     */
    onKey(event) {
      if (!marking) return false;
      if (event.key === 'z' || event.key === 'Z') {
        undo();
        return true;
      }
      const entry = display.get().markKeys.find((one) => one.key === event.key);
      if (!entry) return false;
      addMark({ t: roundTime(getTime()), label: '', kind: entry.label });
      return true;
    },
    /** The view is being left: store a note that is still being typed. */
    destroy() {
      window.removeEventListener('pagehide', storeNote);
      stopListening();
      storeNote();
    },
  };
}
