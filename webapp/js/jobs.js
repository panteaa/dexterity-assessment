/**
 * Watching the analysis queue.
 *
 * The server analyzes one recording at a time and reports progress only when asked.
 * While anything is running or waiting this module asks every two seconds, and it
 * tells its listeners when a recording has finished so that they can reload what is
 * on screen. When the queue is empty it stops asking.
 */

import { api } from './api.js';

/** @typedef {import('./types.js').Jobs} Jobs */

const POLL_MS = 2000;

/** @type {Jobs} */
let snapshot = { running: null, queued: [], recent: [] };
let timer = null;
let latestRequest = 0;
const listeners = new Set();

const keyOf = (job) => `${job.patient}\n${job.recording}`;

function busy(jobs) {
  return [...(jobs.running ? [jobs.running] : []), ...jobs.queued];
}

async function poll() {
  timer = null;
  const request = ++latestRequest;
  let next;
  try {
    next = await api.jobs();
  } catch {
    // The server did not answer. Keep asking only while something was under way.
    if (busy(snapshot).length > 0) schedule();
    return;
  }
  // An answer overtaken by a later request would move the queue backward.
  if (request !== latestRequest) return;

  const still = new Set(busy(next).map(keyOf));
  const finished = busy(snapshot).filter((job) => !still.has(keyOf(job))).map((job) => {
    const outcome = next.recent.find((done) => keyOf(done) === keyOf(job));
    return { patient: job.patient, recording: job.recording, ok: outcome?.ok ?? true, message: outcome?.message ?? '' };
  });
  snapshot = next;
  for (const listener of [...listeners]) listener(snapshot, finished);
  if (still.size > 0) schedule();
}

function schedule() {
  if (timer === null) timer = setTimeout(poll, POLL_MS);
}

/** Ask the server now. Call at start-up and right after anything that queues work. */
export function refreshJobs() {
  clearTimeout(timer);
  poll();
}

/**
 * Subscribe to every answer from the server.
 * @param {(jobs: Jobs, finished: Array<{patient: string, recording: string, ok: boolean, message: string}>) => void} listener
 * @returns {() => void} Call to stop listening.
 */
export function onJobs(listener) {
  listeners.add(listener);
  return () => listeners.delete(listener);
}

/**
 * The state of one recording in the queue, or null when it is not in it.
 * @returns {{state: 'running', step: string, progress: number}|{state: 'queued'}|null}
 */
export function jobOf(patient, recording) {
  const key = keyOf({ patient, recording });
  if (snapshot.running && keyOf(snapshot.running) === key) {
    return { state: 'running', step: snapshot.running.step, progress: snapshot.running.progress };
  }
  return snapshot.queued.some((job) => keyOf(job) === key) ? { state: 'queued' } : null;
}
