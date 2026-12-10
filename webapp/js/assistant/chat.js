/**
 * The chat panel: questions about the recordings in scope, answered from their
 * results.
 *
 * The server refuses what the results cannot answer (a diagnosis, what to do, how
 * other patients do) before any model is asked, checks every answer against the
 * facts it was given, and keeps the conversation with the patient's results, not in
 * the browser. Each answer lists the facts it used. With no language model set up
 * the server still answers, by listing the facts that match the question.
 */

import { onResize } from '../canvas.js';
import { h, replace } from '../dom.js';
import { term, tip, tipLines } from '../tip.js';
import { refChips, scopeLine } from './parts.js';
import { askChat, chatThread, clearChat, system } from './server.js';

/** @typedef {import('./server.js').Turn} Turn */
/** @typedef {import('./server.js').Ref} Ref */

/** How many earlier turns go along with a question; the server reads the last six. */
const HISTORY_SENT = 12;
const SHORT_NOTICE = 'Stays on this computer. Leave names out.';
const NOTICE = 'Answers come from the results of the recordings in scope and can be wrong. Check them against the recordings.';

/** Three questions the results can answer, for one recording or for several. */
function suggestions(count) {
  return count > 1
    ? ['Which measures changed most between these recordings?', 'How did the score change?', 'What limits trust in these recordings?']
    : ['What limits trust in this recording?', 'Which values are estimated or unreliable?', 'How did the timed part go?'];
}

/**
 * @param {object} options
 * @param {string} options.patient
 * @param {() => string[]} options.recordings  The recordings in scope, as they are now.
 * @param {(ref: Ref) => void} [options.onRef]  A time or a measure of an answer was selected.
 * @param {(focus: {recordings: string[], measures: string[]}) => void} [options.onFocus]  An answer is about these
 *   recordings and measures, so that the page can show them.
 * @param {AbortSignal} options.signal
 * @param {boolean} [options.showScope]  Show how many recordings are in scope; off where the page already shows it.
 * @returns {{element: HTMLElement, refresh: () => void}}
 */
export function createChatPanel({ patient, recordings, onRef = () => {}, onFocus, signal, showScope = true }) {
  /** @type {Turn[]} */
  let turns = [];
  /** Whether the server keeps the conversation; without that it lasts as long as the page. */
  let kept = true;
  let waiting = false;
  let model = '';
  let notice = NOTICE;

  const scope = h('div');
  const about = h('p', { class: 'assistant-chat__model', hidden: true });
  const thread = h('div', { class: 'assistant-chat__thread', role: 'log', 'aria-live': 'polite', 'aria-label': 'Conversation' });
  const suggested = h('div', { class: 'assistant-chat__suggested' });
  const box = h('textarea', { id: 'assistant-question', class: 'input assistant-chat__box', rows: 2, maxlength: 500, placeholder: 'Ask about these recordings',
    onkeydown: (event) => {
      // Enter sends; with Shift it starts a new line. An Enter that ends a composed character is left to the keyboard.
      if (event.key !== 'Enter' || event.shiftKey || event.isComposing) return;
      event.preventDefault();
      ask(box.value);
    } });
  const send = h('button', { class: 'button button--primary', type: 'submit' }, 'Send');
  const clear = tip(h('button', { class: 'link assistant-chat__clear', type: 'button', hidden: true, onclick: forget }, 'Clear'),
    'Removes this conversation from the patient’s results.');
  // One line by the question box, always in view; the full notice is its hover help.
  const foot = h('p', { class: 'assistant-chat__notice', tabindex: 0 }, SHORT_NOTICE);
  // Once a conversation has started, the suggested questions fold into one line to get out of the way.
  const more = h('details', { class: 'assistant-chat__more' }, h('summary', null, 'Suggested questions'), suggested);
  // The conversation is the only part that scrolls. Clear is above it and the question box below it, so that
  // neither ever scrolls out of view.
  const element = h('section', { class: 'assistant assistant-chat' },
    h('div', { class: 'assistant-chat__head' }, scope, clear),
    about, thread, more,
    h('form', { class: 'assistant-chat__form', onsubmit: (event) => {
      event.preventDefault();
      ask(box.value);
    } },
    h('label', { class: 'visually-hidden', for: 'assistant-question' }, 'Your question'), box, send),
    foot);

  // The newest turn is kept in view until the clinician scrolls up to read an earlier one, and again once they are
  // back at the end. The panel's own scrolling is distinguished from theirs by the position it last set.
  let following = true;
  let putAt = -1;
  thread.addEventListener('scroll', () => {
    if (Math.abs(thread.scrollTop - putAt) <= 1) return;
    following = thread.scrollHeight - thread.scrollTop - thread.clientHeight < 24;
  });

  /** Bring the newest turn into view: the end of the conversation, or the question when its answer is taller than the panel. */
  function showLatest() {
    const last = thread.lastElementChild;
    if (!last || thread.clientHeight === 0) return;
    const question = last.previousElementSibling?.dataset.role === 'clinician' ? last.previousElementSibling : last;
    const end = thread.scrollHeight - thread.clientHeight;
    const top = question.offsetTop - thread.offsetTop;
    const tall = thread.scrollHeight - top > thread.clientHeight;
    thread.scrollTop = Math.max(0, tall ? Math.min(top - 2, end) : end);
    putAt = thread.scrollTop;
  }
  // A panel that was closed, or on a tab that did not show, has no height to scroll in until it is opened.
  const stopWatching = onResize(thread, () => {
    if (following) showLatest();
  });
  signal.addEventListener('abort', stopWatching);

  /**
   * How an answer was produced. The server's first sentence says who answered; the rest (how the answer was
   * checked, and whether a first one was set aside) is the hover help of a short label after it.
   * @param {string} detail
   */
  function detailNode(detail) {
    const [, first, rest] = /^(.*?[.!?])\s+(.+)$/s.exec(detail) ?? [null, detail, ''];
    return h('p', { class: 'assistant-chat__detail' }, first, rest && [' ', term('How it was checked', rest)]);
  }

  /** @param {Turn} turn */
  function turnNode(turn) {
    if (turn.role !== 'assistant') return h('div', { class: 'assistant-chat__turn', dataset: { role: 'clinician' } }, h('p', null, turn.text));
    const facts = turn.facts ?? [];
    return h('div', { class: 'assistant-chat__turn', dataset: turn.refused ? { role: 'assistant', refused: 'true' } : { role: 'assistant' } },
      turn.refused && h('p', { class: 'assistant-chat__label' }, 'Not answered'),
      h('p', { class: 'assistant-chat__text' }, turn.text, ' ', refChips(turn.refs, onRef)),
      turn.detail && detailNode(turn.detail),
      turn.moved && h('p', { class: 'assistant-chat__moved' }, 'View updated'),
      facts.length > 0 && h('details', { class: 'assistant-chat__facts' },
        h('summary', null, `Facts used (${facts.length})`),
        h('ul', null, facts.map((fact) => h('li', null, fact)))));
  }

  function render() {
    const count = recordings().length;
    if (showScope) replace(scope, scopeLine(count));
    replace(thread,
      turns.length === 0 && !waiting && h('p', { class: 'assistant__empty' }, count > 0 ? 'Ask a question about the recordings in scope, or pick one below.'
        : 'No recording is in scope. Select one or more recordings that are analyzed and up to date.'),
      turns.map(turnNode),
      waiting && h('div', { class: 'assistant-chat__turn assistant-chat__turn--waiting', dataset: { role: 'assistant' } },
        h('p', null, model ? 'The language model is answering…' : 'Looking through the results…')));
    replace(suggested, !waiting && count > 0 && suggestions(count).map((question) => h('button', { class: 'assistant-chat__suggestion', type: 'button',
      onclick: () => ask(question) }, question)));
    box.disabled = send.disabled = waiting || count === 0;
    box.placeholder = count === 1 ? 'Ask about this recording' : 'Ask about these recordings';
    clear.hidden = turns.length === 0 || waiting;
    more.hidden = waiting || count === 0;
    more.open = turns.length === 0;
    tip(foot, tipLines(notice, notice !== NOTICE && NOTICE));
    if (following) showLatest();
  }

  async function ask(text) {
    const question = text.trim();
    const ids = recordings();
    if (!question || waiting || ids.length === 0) return;
    // The server reads only the last few turns and refuses a very long list.
    const history = turns.slice(-HISTORY_SENT).map(({ role, text: said }) => ({ role, text: said }));
    turns.push({ role: 'clinician', text: question });
    box.value = '';
    waiting = true;
    // Asking is itself a move to the end of the conversation.
    following = true;
    render();
    try {
      const reply = await askChat(patient, ids, question, history, signal);
      const focus = reply.focus ?? { recordings: [], measures: [] };
      const moved = Boolean(onFocus) && !reply.refused && ((focus.recordings ?? []).length > 0 || (focus.measures ?? []).length > 0);
      turns.push({ role: 'assistant', text: reply.answer, refused: reply.refused, facts: reply.facts, refs: reply.refs, detail: reply.detail, moved });
      if (reply.notice) notice = reply.notice;
      if (moved) onFocus({ recordings: focus.recordings ?? [], measures: focus.measures ?? [] });
    } catch (error) {
      if (signal.aborted) return;
      // The server's message is shown as it is: it names the recording that blocks the answer.
      turns.push({ role: 'assistant', text: error.message, refused: true });
    }
    waiting = false;
    render();
    box.focus();
  }

  async function forget() {
    if (!window.confirm('Clear this conversation? It is removed from the patient’s results.')) return;
    try {
      if (kept) await clearChat(patient);
    } catch (error) {
      window.alert(`The conversation could not be cleared. ${error.message}`);
      return;
    }
    turns = [];
    render();
  }

  render();
  Promise.all([system(signal), chatThread(patient, signal)]).then(([computer, stored]) => {
    const { configured, reachable } = computer.language_model;
    model = reachable ? configured : '';
    about.hidden = Boolean(model);
    replace(about, configured ? 'The language model program is not running on this computer, so answers list the matching facts only. '
      : 'No language model is chosen, so answers list the matching facts only. ', h('a', { href: '#/settings' }, 'Settings'));
    kept = stored !== null;
    // A question asked before the stored turns arrived stays after them.
    turns = [...(stored?.turns ?? []), ...turns];
    if (stored?.notice) notice = stored.notice;
    render();
  }).catch((error) => {
    if (signal.aborted) return;
    about.hidden = false;
    about.textContent = `The conversation could not be loaded. ${error.message}`;
  });

  return { element, refresh: render };
}
