/**
 * The app's side of the web API described in docs/api.md.
 *
 * Every request goes to the server that served this page; nothing is ever sent
 * anywhere else. Patient and recording names are folder names and may contain any
 * character, so each one is encoded on its way into a URL.
 *
 * A review is saved as a whole, and a view later saves back whatever it read. A
 * read that overtakes a save would therefore undo it. Two rules prevent that:
 * within a page, no request is sent while a save is unanswered; and after a
 * reload, the new page re-reads a record until the server has what the old page
 * was still sending (`readAfterLeaving`).
 */

/** @typedef {import('./types.js').Review} Review */
/** @typedef {import('./types.js').Settings} Settings */

/** A request the server refused or could not complete; `message` can be shown as it is. */
class ApiError extends Error {
  /** @param {string} message @param {number} status HTTP status, 0 when the server was not reached. */
  constructor(message, status) {
    super(message);
    this.status = status;
  }
}

function path(...segments) {
  return `/api/${segments.map(encodeURIComponent).join('/')}`;
}

/**
 * The server states problems as {"detail": "a sentence"} or, for a body it rejects,
 * as a list naming each field.
 */
async function problemText(response) {
  try {
    const { detail } = await response.json();
    if (typeof detail === 'string') return detail;
    if (Array.isArray(detail)) return detail.map((d) => `${d.loc.slice(1).join(' ')}: ${d.msg}`).join('; ');
  } catch {
    // Not JSON (an internal error page, for instance): fall through to the generic message.
  }
  return `The server could not do this (error ${response.status}).`;
}

/** Saves the server has not answered yet. */
const unanswered = new Set();

async function request(method, url, { body, signal, keepalive } = {}) {
  // With no save under way the request leaves at once; a save made while the page
  // is being closed depends on that.
  if (unanswered.size > 0) await Promise.allSettled([...unanswered]);
  let response;
  try {
    response = await fetch(url, {
      method,
      signal,
      keepalive,
      headers: body === undefined ? undefined : { 'Content-Type': 'application/json' },
      body: body === undefined ? undefined : JSON.stringify(body),
    });
  } catch (error) {
    if (error.name === 'AbortError') throw error;
    throw new ApiError('The app cannot reach its server. Check that the program is still running on this computer.', 0);
  }
  if (!response.ok) throw new ApiError(await problemText(response), response.status);
  return response;
}

async function json(method, url, options) {
  return (await request(method, url, options)).json();
}

// ---- a save that is still on its way when the page is left -------------------

const LEFT_KEY = 'ue-assess.unanswered';
/** How often, and how many times, a record is read again while a save of it is awaited: five seconds in all. */
const AGAIN_MS = 250;
const AGAIN_TIMES = 20;

/**
 * A fingerprint of a value: equal values give the same number, whatever the
 * order of their entries. Only fingerprints are kept in the browser, never what
 * was typed or whom it is about.
 */
function fingerprint(value) {
  const text = JSON.stringify(value, (key, part) => (part && typeof part === 'object' && !Array.isArray(part)
    ? Object.fromEntries(Object.keys(part).sort().map((name) => [name, part[name]])) : part));
  let hash = 2166136261;
  for (let i = 0; i < text.length; i++) hash = Math.imul(hash ^ text.charCodeAt(i), 16777619);
  return hash >>> 0;
}

/** The unanswered saves of this tab, by record: {fingerprint of its name: fingerprint of what was sent}. */
function readLeft() {
  try {
    return JSON.parse(sessionStorage.getItem(LEFT_KEY)) ?? {};
  } catch {
    return {};
  }
}

function writeLeft(left) {
  try {
    sessionStorage.setItem(LEFT_KEY, JSON.stringify(left));
  } catch {
    // Storage is refused: a reloaded page then reads once, without waiting.
  }
}

// What the page before this one, in this tab, was still saving when it was left.
const leftUnanswered = readLeft();
writeLeft({});

/** Names of the records that are saved as a whole. */
export const records = {
  review: (patient, recording) => `review\n${patient}\n${recording}`,
};

/**
 * Send a save. `keepalive` lets the request finish even if the page is being
 * closed, so that what was typed just before leaving is not lost.
 * @param {string} url
 * @param {object} body
 * @param {string} record  One of `records`.
 * @param {*} sent         What the record holds once this save has arrived.
 */
async function save(url, body, record, sent) {
  const [name, print] = [fingerprint(record), fingerprint(sent)];
  writeLeft({ ...readLeft(), [name]: print });
  const answer = json('PUT', url, { body, keepalive: true });
  unanswered.add(answer);
  try {
    return await answer;
  } finally {
    unanswered.delete(answer);
    const left = readLeft();
    // A later save of the same record may have replaced the entry by now.
    if (left[name] === print) {
      delete left[name];
      writeLeft(left);
    }
  }
}

/**
 * Read a record that the page before this one may still have been saving when it
 * was left. The read is repeated until the server holds what that page sent. If
 * that does not happen within five seconds, the save was lost and the server's copy is used.
 * @template T
 * @param {string} record                One of `records`.
 * @param {() => Promise<T>} read
 * @param {(answer: T) => *} sentOf      Extracts the record from an answer, in the form in which it is sent.
 * @returns {Promise<T>}
 */
export async function readAfterLeaving(record, read, sentOf) {
  const name = fingerprint(record);
  const awaited = leftUnanswered[name];
  delete leftUnanswered[name];
  let answer = await read();
  for (let times = 0; awaited !== undefined && fingerprint(sentOf(answer)) !== awaited && times < AGAIN_TIMES; times++) {
    await new Promise((resolve) => { setTimeout(resolve, AGAIN_MS); });
    answer = await read();
  }
  return answer;
}

/**
 * Storing something that can change faster than the server answers (dragging a
 * handle, then typing a note). The returned function is called whenever the state
 * has changed; `send` then sends the current state, one request at a time, so
 * an older request can never overwrite a newer one.
 * @template T
 * @param {() => Promise<T>} send
 * @param {object} handlers
 * @param {(answer: T) => void} handlers.onSaved      The server has stored the latest state; its answer.
 * @param {(error: Error) => void} handlers.onFailed  A save was refused or did not arrive.
 * @returns {() => void}
 */
export function latestOnly(send, { onSaved, onFailed }) {
  let unsent = false;
  let sending = false;
  return async () => {
    unsent = true;
    if (sending) return;
    sending = true;
    while (unsent) {
      unsent = false;
      try {
        const answer = await send();
        if (!unsent) onSaved(answer);
      } catch (error) {
        onFailed(error);
      }
    }
    sending = false;
  };
}

export const api = {
  /** @returns {Promise<import('./types.js').PatientRow[]>} */
  patients: ({ refresh = false, signal } = {}) => json('GET', path('patients') + (refresh ? '?refresh=true' : ''), { signal }),

  /** @returns {Promise<{id: string, folders: string[], recordings: import('./types.js').RecordingRow[]}>} */
  patient: (patient, signal) => json('GET', path('patients', patient), { signal }),

  /** @returns {Promise<import('./types.js').RecordingResult>} */
  recording: (patient, recording, signal) => json('GET', path('recordings', patient, recording), { signal }),

  /** Address of a preview video or binary series of a recording. */
  fileUrl: (patient, recording, name) => path('recordings', patient, recording, 'file', name),

  /** @returns {Promise<ArrayBuffer>} */
  file: async (patient, recording, name, signal) => (await request('GET', api.fileUrl(patient, recording, name), { signal })).arrayBuffer(),

  /**
   * Store the clinician's review.
   * @param {Review} review
   * @returns {Promise<{saved: boolean, review: Review, analysis_queued: boolean}>}
   *   `review` is the review as stored. `analysis_queued` is true when an analysis will read this save: the
   *   server queued the quick steps again, or an analysis already queued or running reaches the test after
   *   it. It is false when the save changed nothing the analysis reads, and also when the recording has not
   *   been analyzed as far as its hand positions and nothing is queued for it: the change is then read when
   *   the recording is analyzed.
   */
  saveReview: (patient, recording, review) => save(path('recordings', patient, recording, 'review'), review,
    records.review(patient, recording), review),

  /**
   * Queue a recording for analysis. Without `from` only the steps that are missing
   * or out of date run; with it, that step and every later one run again.
   * @param {string} [from]  A step of the analysis, for example "task".
   */
  processRecording: (patient, recording, from) => json('POST', path('recordings', patient, recording, 'process'),
    { body: from ? { from } : undefined }),

  processPatient: (patient) => json('POST', path('patients', patient, 'process')),

  /** @returns {Promise<import('./types.js').Jobs>} */
  jobs: () => json('GET', path('jobs')),

  /** @returns {Promise<{groups: import('./types.js').CompareGroup[], notes: string[]}>} */
  compare: (patient, recordings, signal) => json('POST', path('compare'), { body: { patient, recordings }, signal }),

  /** @returns {Promise<Settings>} */
  settings: (signal) => json('GET', path('settings'), { signal }),

  /** @param {Settings} settings @returns {Promise<Settings>} */
  saveSettings: (settings) => json('PUT', path('settings'), { body: settings }),

  /** @returns {Promise<import('./types.js').System>} */
  system: (signal) => json('GET', path('system'), { signal }),

  /** @returns {Promise<import('./types.js').Models>} */
  models: (signal) => json('GET', path('models'), { signal }),

  /**
   * Have the server fetch the model files from their publishers; follow it with `models`.
   * @returns {Promise<import('./types.js').Models>}
   */
  downloadModels: () => json('POST', path('models', 'download')),

  /**
   * Have the server copy the model files from a folder on this computer, checking each one.
   * @param {string} folder  Full path.
   * @returns {Promise<import('./types.js').Models>}
   */
  copyModels: (folder) => json('POST', path('models', 'copy'), { body: { folder } }),

  /** Stop the installed app (only where `System.can_quit`). */
  quit: () => json('POST', path('quit')),
};
