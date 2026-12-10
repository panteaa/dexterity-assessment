/**
 * The assistant's requests to the app's own server: the report, the stored edits
 * of a report, and the chat with its stored thread (docs/api.md).
 *
 * An older server that lacks these addresses still works: the report is then laid
 * out from the fields it has always sent, a question goes to the older /api/ask,
 * and what cannot be stored is reported instead of failing.
 */

/** A request the server refused or could not complete; `message` can be shown as it is. */
class Refused extends Error {
  /** @param {string} message @param {number} status HTTP status, 0 when the server was not reached. */
  constructor(message, status) {
    super(message);
    this.status = status;
  }
}

const enc = encodeURIComponent;

async function problemText(response) {
  try {
    const { detail } = await response.json();
    if (typeof detail === 'string') return detail;
    if (Array.isArray(detail)) return detail.map((d) => `${d.loc.slice(1).join(' ')}: ${d.msg}`).join('; ');
  } catch {
    // Not JSON: fall through to the generic message.
  }
  return `The server could not do this (error ${response.status}).`;
}

async function send(method, url, { body, signal } = {}) {
  let response;
  try {
    response = await fetch(url, {
      method,
      signal,
      headers: body === undefined ? undefined : { 'Content-Type': 'application/json' },
      body: body === undefined ? undefined : JSON.stringify(body),
    });
  } catch (error) {
    if (error.name === 'AbortError') throw error;
    throw new Refused('The app cannot reach its server. Check that the program is still running on this computer.', 0);
  }
  if (!response.ok) throw new Refused(await problemText(response), response.status);
  return response.json();
}

/** The server has no such address: it is older than this part of the app. */
const unknownAddress = (error) => error.status === 404 || error.status === 405;

export const FORMATS = [
  ['soap', 'SOAP'],
  ['dap', 'DAP'],
  ['narrative', 'Narrative'],
  ['bullets', 'Bullets'],
];

/**
 * @typedef {{recording: string, t?: number, measure?: string, label?: string}} Ref
 * @typedef {{text: string, refs: Ref[], detail?: string, role?: 'lead'}} Sentence  `detail` is what the short text leaves out, for
 *   its hover help; a `lead` names the recording the sentences after it are about.
 * @typedef {{key: string, title: string, source: 'software'|'model', layout?: 'paragraph'|'list', sentences: Sentence[]}} Section
 * @typedef {object} Report
 * @property {string} patient
 * @property {string} generated
 * @property {Array<{id: string, name: string, started_at: string|null, when: string, task: string|null, hand: string|null}>} recordings
 * @property {string} format
 * @property {Section[]} sections
 * @property {{status: 'passed'|'removed'|'flags'|'skipped', items: string[], removed?: number}} check
 * @property {string|null} model
 * @property {Array<{title: string, columns: string[], rows: Array<Array<string|number|null>>}>} tables
 * @property {string} notice
 */

/**
 * A report from a server that sends no sections: one section per recording from its
 * sentences, the comparison sentences after them, and the drafted summary, if any, last.
 * @returns {Report}
 */
function fromOlderServer(note) {
  const CHANGE = 'Change over time';
  const ofOne = (sentence) => sentence.recordings.length === 1 && sentence.section !== CHANGE;
  const sections = note.recordings.map((recording) => ({
    key: recording.id,
    title: recording.when,
    source: 'software',
    layout: 'list',
    sentences: note.sentences.filter((s) => ofOne(s) && s.recordings[0] === recording.id)
      .map((s) => ({ text: s.short, refs: [] })),
  }));
  const change = note.sentences.filter((s) => !ofOne(s));
  if (change.length > 0) sections.push({ key: 'change', title: CHANGE, source: 'software', layout: 'list', sentences: change.map((s) => ({ text: s.text, refs: [] })) });
  const drafted = note.prose?.status === 'checked';
  if (drafted) sections.push({ key: 'summary', title: 'Summary', source: 'model', sentences: [{ text: note.prose.text, refs: [] }] });
  const check = !note.prose ? { status: 'skipped', items: [] }
    : drafted ? { status: 'passed', items: [] }
      : { status: 'flags', items: [note.prose.detail].filter(Boolean) };
  return { ...note, format: 'narrative', sections, check, model: drafted ? note.prose.model : null };
}

/**
 * Have the report written.
 * @param {string} patient
 * @param {string[]} recordings
 * @param {string} format  One of FORMATS.
 * @param {boolean} prose  Let the local language model write the closing part.
 * @param {AbortSignal} [signal]
 * @param {boolean|null} [rom]  Include the range of motion of each recording; null leaves it to the server, which
 *   includes it for one recording and not for several.
 * @returns {Promise<Report>}
 */
export async function writeReport(patient, recordings, format, prose, signal, rom = null) {
  let answer;
  try {
    answer = await send('POST', '/api/report', { body: { patient, recordings, format, prose, ...(rom === null ? {} : { rom }) }, signal });
  } catch (error) {
    // A server that knows no formats refuses the field (422); asked without it, it writes the report it knows.
    if (error.status !== 422) throw error;
    answer = await send('POST', '/api/report', { body: { patient, recordings, prose }, signal });
  }
  return Array.isArray(answer.sections) ? answer : fromOlderServer(answer);
}

/**
 * The clinician's edited reports of a patient, by selection and format; null from a
 * server that cannot store them.
 * @returns {Promise<Object<string, {recordings: string[], format: string, text: string, edited: boolean, reviewer: string, updated: string}>|null>}
 */
export async function storedReports(patient, signal) {
  try {
    return await send('GET', `/api/patients/${enc(patient)}/reports`, { signal });
  } catch (error) {
    if (unknownAddress(error)) return null;
    throw error;
  }
}

/**
 * Store the edited text of a report for one selection and format; an empty text removes it.
 * @returns {Promise<object>}  Every stored report of the patient.
 */
export function storeReport(patient, recordings, format, text, reviewer) {
  return send('PUT', `/api/patients/${enc(patient)}/reports`, { body: { recordings, format, text, edited: true, reviewer } });
}

/**
 * What is stored for a selection and a format. The same recordings in any order are
 * the same selection.
 */
export function storedFor(reports, recordings, format) {
  const selection = (ids) => [...ids].sort().join('\n');
  return Object.values(reports ?? {}).find((entry) => entry.format === format && selection(entry.recordings) === selection(recordings));
}

/**
 * @typedef {object} Turn
 * @property {'clinician'|'assistant'} role
 * @property {string} text
 * @property {boolean} [refused]
 * @property {string[]} [facts]
 * @property {Ref[]} [refs]
 * @property {{recordings: string[], measures: string[]}} [focus]
 * @property {string} [status]
 * @property {string} [detail]  One sentence on how the answer was produced.
 * @property {string|null} [model]
 * @property {boolean} [moved]  Set by the chat panel, not the server: the answer changed what the page shows.
 */

/**
 * The stored conversation about a patient, with the server's standing notice about
 * the chat; null from a server that keeps no conversation.
 * @returns {Promise<{turns: Turn[], notice: string}|null>}
 */
export async function chatThread(patient, signal) {
  try {
    const answer = await send('GET', `/api/patients/${enc(patient)}/chat`, { signal });
    return { turns: answer.turns ?? [], notice: answer.notice ?? '' };
  } catch (error) {
    if (unknownAddress(error)) return null;
    throw error;
  }
}

export function clearChat(patient) {
  return send('DELETE', `/api/patients/${enc(patient)}/chat`);
}

/**
 * Ask a question about the recordings in scope.
 * @param {Array<{role: 'clinician'|'assistant', text: string}>} history  The turns before this one, oldest first; the server reads the last few.
 * @returns {Promise<{answer: string, refused: boolean, facts: string[], refs: Ref[],
 *   focus: {recordings: string[], measures: string[]}|null, model: string|null, status: string, notice?: string, detail?: string}>}
 */
export async function askChat(patient, recordings, question, history, signal) {
  try {
    return await send('POST', '/api/chat', { body: { patient, recordings, question, history }, signal });
  } catch (error) {
    if (!unknownAddress(error)) throw error;
  }
  const older = await send('POST', '/api/ask', { body: { patient, recordings, question }, signal });
  return { answer: older.status === 'unavailable' ? older.detail : older.answer, refused: older.status === 'unavailable',
    facts: older.facts ?? [], refs: [], focus: null, model: null, status: older.status, detail: older.detail };
}

export function system(signal) {
  return send('GET', '/api/system', { signal });
}

export function settings(signal) {
  return send('GET', '/api/settings', { signal });
}
