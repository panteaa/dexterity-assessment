/**
 * Pieces the report panel and the chat panel share: the links from a sentence to
 * the moment or the measure it is about (the sentence itself when it is about one
 * recording, small buttons after it otherwise), and the line that shows the
 * panel's scope.
 */

import { h } from '../dom.js';
import { formatNoteTime, formatSeconds, plural } from '../format.js';
import { tip, tipLines } from '../tip.js';

/** @typedef {import('./server.js').Ref} Ref */

/**
 * When a recording was made, read from its id where nothing better is known: the
 * recorder names a recording by the date and time it began.
 */
function whenFromId(id) {
  const stamp = /(\d{4})(\d{2})(\d{2})_(\d{2})(\d{2})(\d{2})/.exec(id);
  if (!stamp) return undefined;
  const [, year, month, day, hour, minute, second] = stamp;
  const iso = `${year}-${month}-${day}T${hour}:${minute}:${second}`;
  return formatNoteTime(iso);
}

/**
 * The references of a sentence as small buttons after it: a time goes to that
 * moment of its recording, "measure" to the measure the sentence is about (with
 * every measure it names in `measures`, where there are several). The sentence
 * itself names the recording and the measure, so the buttons do not, unless the
 * moments belong to several recordings: then each button names its recording.
 * @param {Ref[]|undefined} refs
 * @param {(ref: Ref) => void} onRef
 * @param {(id: string) => string|undefined} [whenOf]  The date and time of a recording, by its id, where known.
 * @returns {HTMLElement|null}
 */
export function refChips(refs, onRef, whenOf = () => undefined) {
  const chips = [];
  const timed = new Set((refs ?? []).filter((ref) => typeof ref.t === 'number').map((ref) => ref.recording));
  for (const ref of refs ?? []) {
    const when = whenOf(ref.recording) ?? whenFromId(ref.recording);
    const of = when ? ` in the recording of ${when}` : '';
    if (typeof ref.t === 'number') {
      const text = timed.size > 1 && when ? `${when.replace(/, \d{4}/, '')} · ${formatSeconds(ref.t, 1)}` : formatSeconds(ref.t, 1);
      chips.push({ kind: 'time', key: `${ref.recording} ${ref.t}`, text, says: `Show this moment${of}.`,
        ref: { recording: ref.recording, t: ref.t } });
    }
  }
  // One button for the measures of a sentence, however many recordings or measures it names.
  const measures = [...new Set((refs ?? []).map((ref) => ref.measure).filter(Boolean))];
  if (measures.length > 0) {
    const first = refs.find((ref) => ref.measure);
    chips.push({ kind: 'measure', key: 'measure', text: 'measure', says: measures.length > 1 ? 'Show these measures.' : 'Show this measure.',
      ref: { recording: first.recording, measure: first.measure, measures } });
  }
  const distinct = chips.filter((chip, i) => chips.findIndex((other) => other.key === chip.key) === i);
  if (distinct.length === 0) return null;
  return h('span', { class: 'assistant__refs' }, distinct.map((chip) => tip(h('button', { class: 'assistant__ref', type: 'button',
    dataset: { kind: chip.kind }, onclick: () => onRef(chip.ref) }, chip.text), chip.says)));
}

/**
 * A sentence of a report. Selecting the sentence goes to what it is about: its
 * moment (shown small after it) when it names one, its measure, or both. A
 * sentence that names several moments, as a comparison of recordings does, has a
 * small button for each after it, and selecting the sentence goes to its measure.
 * What the short sentence leaves out (`detail`) is its hover help.
 * @param {import('./server.js').Sentence} said
 * @param {(ref: Ref) => void} onRef
 * @param {(id: string) => string|undefined} [whenOf]
 * @returns {Array<Node|string|null>|Node}
 */
export function sentenceNode(said, onRef, whenOf) {
  const refs = said.refs ?? [];
  const timed = refs.filter((ref) => typeof ref.t === 'number');
  const moments = [...new Set(timed.map((ref) => `${ref.recording} ${ref.t}`))];
  const measures = [...new Set(refs.map((ref) => ref.measure).filter(Boolean))];
  // The line that names a recording heads the lines about it.
  if (said.role === 'lead') return h('strong', { class: 'assistant__lead' }, said.text);
  const one = moments.length === 1;
  if (!one && measures.length === 0) {
    const words = said.detail ? tip(h('span', { class: 'assistant__plain', tabindex: 0 }, said.text), said.detail) : said.text;
    return [words, ' ', refChips(refs, onRef, whenOf)];
  }
  const ref = { recording: (one ? timed[0] : refs.find((each) => each.measure)).recording };
  if (one) ref.t = timed[0].t;
  if (measures.length > 0) Object.assign(ref, { measure: measures[0], measures });
  const shows = [one && 'this moment', measures.length > 1 ? 'these measures' : measures.length > 0 && 'this measure'].filter(Boolean);
  const line = h('span', { class: 'assistant__line', role: 'button', tabindex: 0, dataset: { kind: one ? 'time' : 'measure' },
    onclick: () => onRef(ref),
    onkeydown: (event) => {
      if (event.key !== 'Enter' && event.key !== ' ') return;
      event.preventDefault();
      onRef(ref);
    } },
  said.text, one && h('span', { class: 'assistant__at' }, formatSeconds(ref.t, 1)));
  tip(line, tipLines(said.detail, `Select to show ${shows.join(' and ')}.`));
  return one ? line : [line, ' ', refChips(timed, onRef, whenOf)];
}

/** "Scope: 3 recordings", or what to do when there is none. */
export function scopeLine(count) {
  return h('p', { class: 'assistant__scope' }, h('span', { class: 'assistant__scope-label' }, 'Scope'),
    count > 0 ? plural(count, 'recording') : 'no recording');
}
