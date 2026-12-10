/**
 * What the clinician entered for one recording, and saving it to the server.
 *
 * The server stores a review as a whole, so every change sends the complete review.
 */

import { api, latestOnly, readAfterLeaving, records } from '../api.js';

/** @typedef {import('../types.js').Review} Review */

/** The entries of a review that the analysis reads (docs/api.md, "Clinician review"); the others are only stored. */
const READ_BY_THE_ANALYSIS = ['task', 'hand', 'trial_start_s', 'trial_end_s', 'penalties'];
/** The entries that answer a request of the quality panel: the test and the hand (results.ANSWERED_BY on the server). */
const ANSWERING = ['task', 'hand'];

/**
 * A complete review from whatever the server has stored, which may be nothing yet.
 * @param {Partial<Review>} stored
 * @param {string} reviewer  Who is reviewing now; their name goes with whatever they save.
 * @returns {Review}
 */
function complete(stored, reviewer) {
  return {
    task: stored.task ?? null,
    hand: stored.hand ?? null,
    trial_start_s: stored.trial_start_s ?? null,
    trial_end_s: stored.trial_end_s ?? null,
    // Null means the clinician has not entered penalties. It must stay null through
    // every other change: zeros would state that none occurred.
    penalties: stored.penalties ?? null,
    clinician_score: stored.clinician_score ?? null,
    excluded: stored.excluded ?? false,
    note: stored.note ?? '',
    marks: stored.marks ?? [],
    reviewer,
  };
}

/**
 * A recording with its review, read after any save that was under way when the
 * page was reloaded has arrived (see api.js).
 * @returns {Promise<import('../types.js').RecordingResult>}
 */
export function readRecording(patient, recording, signal) {
  return readAfterLeaving(records.review(patient, recording), () => api.recording(patient, recording, signal),
    (result) => complete(result.review, result.review.reviewer ?? ''));
}

/**
 * @param {string} patient
 * @param {string} recording
 * @param {Partial<Review>} stored  The review as the server returned it.
 * @param {string} reviewer         The name set on the Settings page.
 * @param {object} handlers
 * @param {(saved: {queued: boolean, read: boolean, answers: boolean}) => void} handlers.onSaved
 *   The server has stored the latest state. `read`: the save changed an entry the analysis reads.
 *   `queued`: an analysis will read it now (api.saveReview); a change that is read but not queued
 *   waits until the recording is analyzed. `answers`: it changed the test or the hand, which may
 *   answer a request of the quality panel.
 * @param {(error: Error) => void} handlers.onFailed  A save was refused or did not arrive.
 */
export function createReview(patient, recording, stored, reviewer, { onSaved, onFailed }) {
  let review = complete(stored, reviewer);
  // When saves follow in quick succession every one is answered, but only the last
  // answer is reported. A report therefore covers what changed since the previous
  // report, and whether any answer since then queued an analysis.
  let reported = stored;
  let queued = false;
  const store = latestOnly(async () => {
    const answer = await api.saveReview(patient, recording, review);
    queued ||= answer.analysis_queued;
    return answer;
  }, {
    onSaved(answer) {
      // The server writes an entry the same way every time, so equal entries give equal text.
      const changed = (keys) => keys.some((key) => JSON.stringify(answer.review[key] ?? null) !== JSON.stringify(reported[key] ?? null));
      onSaved({ queued, read: changed(READ_BY_THE_ANALYSIS), answers: changed(ANSWERING) });
      reported = answer.review;
      queued = false;
    },
    onFailed,
  });

  return {
    /** @returns {Review} */
    get: () => review,
    /**
     * Change part of the review and store it.
     * @param {Partial<Review>} patch
     */
    change(patch) {
      review = { ...review, ...patch };
      store();
    },
  };
}
