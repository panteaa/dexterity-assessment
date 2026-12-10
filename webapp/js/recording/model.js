/**
 * One recording as the recording view uses it: the result from the server plus the
 * per-frame data, which the server keeps in plain binary files next to the result
 * (ue_assess/results.py):
 *
 *   skeleton.f32            float32 [samples, hands, 21, 3]  meters in the table frame, NaN = missing
 *   skeleton_quality.u8     uint8   [samples, hands, 21, 2]  (how obtained, estimated error in mm)
 *   overlay_<serial>.f32    float32 [pictures, hands, 21, 2] pixel position in that camera's picture
 *   curves.f32              float32 [samples, curves]        one column per curve of `result.curves.series`, NaN = not available
 *
 * Hand positions are sampled on a regular clock; overlays are stored per picture of
 * each camera, so a picture and the points drawn on it can never be out of step.
 * Every time in a result, including the times of each camera's pictures, is in
 * seconds on the clock the cameras share.
 */

import { api } from '../api.js';
import { naturalCompare } from '../format.js';
import { POINTS, pointStyle } from '../hand.js';
import { readRecording } from './review.js';

/** @typedef {import('../types.js').RecordingResult} RecordingResult */

/**
 * @typedef {object} CameraModel
 * @property {string} serial
 * @property {string} label            "Camera <name>" for a camera named in Settings, else "Camera <serial>".
 * @property {number} width            Picture size in pixels.
 * @property {number} height
 * @property {string|null} videoUrl    Null when no preview video was made.
 * @property {number} fps              Nominal rate of the video file.
 * @property {Float64Array} times      When every picture in the video was taken, in seconds.
 * @property {Float32Array|null} overlay  Null when the hand cannot be drawn on this camera's picture.
 * @property {[number, number, number]|null} position  The camera's position in meters; null for a camera that could
 *   not be related to the others and so has no place in 3D.
 */

/**
 * @typedef {object} RecordingModel
 * @property {string} patient
 * @property {string} id
 * @property {RecordingResult} result
 * @property {number} duration                 Seconds.
 * @property {CameraModel[]} cameras           The reference camera first, then by serial number.
 * @property {number} hands                    How many hands were followed.
 * @property {number|null} tested              Index of the hand that did the test.
 * @property {{xyz: Float32Array, quality: Uint8Array|null, samples: number, t0: number, dt: number}|null} skeleton
 * @property {Curve[]} curves                  What can be plotted against time; empty when the measures gave none.
 */

/**
 * One quantity followed through the recording, sampled on a regular clock.
 * @typedef {object} Curve
 * @property {string} key
 * @property {string} label
 * @property {string} unit
 * @property {string} group        Under which heading the curve is offered.
 * @property {string} definition
 * @property {import('../types.js').Status} status
 * @property {string[]} reasons
 * @property {number} t0           Time of the first sample, seconds.
 * @property {number} dt           Seconds between samples.
 * @property {Float32Array} values NaN where the quantity is not available.
 */

/** A camera's name as used in its label and in the result's sentences (ue_assess.results.name_cameras on the server). */
function cameraLabel(camera) {
  return `Camera ${camera.name || camera.serial}`;
}

/**
 * Fetch one binary series. Returns null when the file is missing or does not have
 * the size the result states, which happens while an analysis is rewriting it.
 */
async function series(patient, id, info, ArrayType, signal) {
  if (!info) return null;
  try {
    const buffer = await api.file(patient, id, info.file, signal);
    const expected = info.shape.reduce((a, b) => a * b, 1) * ArrayType.BYTES_PER_ELEMENT;
    return buffer.byteLength === expected ? new ArrayType(buffer) : null;
  } catch (error) {
    if (error.name === 'AbortError') throw error;
    return null;
  }
}

/**
 * The curves of a result. A result of the current kind lists them in `curves.series`
 * and keeps their samples side by side in one file; an older one holds the speed of
 * the hand alone, inside the result itself.
 * @returns {Promise<Curve[]>}
 */
async function loadCurves(patient, id, result, signal) {
  const curves = result.curves;
  if (!curves) return [];
  const listed = curves.series ?? [];
  if (listed.length > 0 && curves.file) {
    let buffer = null;
    try {
      buffer = await api.file(patient, id, curves.file, signal);
    } catch (error) {
      if (error.name === 'AbortError') throw error;
    }
    const samples = buffer ? buffer.byteLength / (4 * listed.length) : 0;
    // A file that is being rewritten by an analysis is not a whole number of rows.
    if (samples > 0 && Number.isInteger(samples)) {
      const all = new Float32Array(buffer);
      return listed.map((series, column) => {
        const values = new Float32Array(samples);
        for (let i = 0; i < samples; i++) values[i] = all[i * listed.length + column];
        return { reasons: [], status: 'measured', definition: '', group: '', unit: '', ...series, t0: curves.t0, dt: curves.dt, values };
      });
    }
  }
  if (!curves.speed) return [];
  return [{ key: 'wrist_speed', label: 'Hand speed', unit: 'm/s', group: 'Speed', definition: 'How fast the wrist moves.',
    status: 'measured', reasons: [], t0: curves.speed.t0, dt: curves.speed.dt,
    values: Float32Array.from(curves.speed.values, (value) => (value === null ? NaN : value)) }];
}

/**
 * Load a recording's result and, when it has been analyzed, its per-frame data.
 * @returns {Promise<RecordingModel>}
 */
export async function loadRecording(patient, id, signal) {
  const result = await readRecording(patient, id, signal);
  const info = result.series ?? {};
  const reference = result.calibration?.reference;
  const cameraInfo = [...(result.cameras ?? [])]
    .sort((a, b) => (b.serial === reference) - (a.serial === reference) || naturalCompare(a.serial, b.serial));

  const [curves, xyz, quality, ...overlays] = await Promise.all([
    loadCurves(patient, id, result, signal),
    series(patient, id, info.skeleton, Float32Array, signal),
    series(patient, id, info.skeleton_quality, Uint8Array, signal),
    ...cameraInfo.map((camera) => series(patient, id, info.overlay?.[camera.serial], Float32Array, signal)),
  ]);

  return {
    patient,
    id,
    result,
    duration: result.recording.duration_s ?? 0,
    cameras: cameraInfo.map((camera, i) => ({
      serial: camera.serial,
      label: cameraLabel(camera),
      width: camera.width,
      height: camera.height,
      videoUrl: camera.video ? api.fileUrl(patient, id, camera.video) : null,
      fps: camera.video_fps ?? 60,
      times: Float64Array.from(camera.video_times),
      overlay: overlays[i],
      position: camera.position,
    })),
    hands: result.hands?.length ?? 0,
    tested: result.tested_hand?.index ?? null,
    skeleton: xyz ? { xyz, quality, samples: info.skeleton.shape[0], t0: info.skeleton.t0, dt: info.skeleton.dt } : null,
    curves,
  };
}

/**
 * The picture of a camera that belongs to a moment of the recording: the one taken
 * nearest to it. Returns -1 before the camera's first picture and after its last,
 * allowing for one picture's spacing at either end.
 * @param {Float64Array} times
 * @param {number} t
 */
export function frameAt(times, t) {
  const last = times.length - 1;
  if (last < 0) return -1;
  const spacing = last > 0 ? (times[last] - times[0]) / last : 0;
  if (t < times[0] - spacing || t > times[last] + spacing) return -1;
  let low = 0;
  let high = last;
  while (low < high) {
    const middle = (low + high) >> 1;
    if (times[middle] < t) low = middle + 1;
    else high = middle;
  }
  return low > 0 && t - times[low - 1] <= times[low] - t ? low - 1 : low;
}

/**
 * The hand-position sample nearest to a moment, or -1 outside the sampled time.
 * @param {RecordingModel['skeleton']} skeleton
 * @param {number} t
 */
export function sampleAt(skeleton, t) {
  const sample = Math.round((t - skeleton.t0) / skeleton.dt);
  return sample >= 0 && sample < skeleton.samples ? sample : -1;
}

/**
 * How to draw one point of one hand at one sample (see hand.js).
 * @param {RecordingModel} model
 */
export function styleAt(model, sample, hand, point) {
  const { quality } = model.skeleton;
  // Without the quality file nothing is known about a point, and it is drawn as uncertain.
  if (!quality) return 'uncertain';
  const at = ((sample * model.hands + hand) * POINTS + point) * 2;
  return pointStyle(quality[at], quality[at + 1], model.result.uncertain_mm);
}

/**
 * Position of one point of one hand at one sample, in meters, or null when missing.
 * @param {RecordingModel} model
 * @returns {[number, number, number]|null}
 */
export function positionAt(model, sample, hand, point) {
  const { xyz } = model.skeleton;
  const at = ((sample * model.hands + hand) * POINTS + point) * 3;
  return Number.isNaN(xyz[at]) ? null : [xyz[at], xyz[at + 1], xyz[at + 2]];
}

/**
 * Where one point of one hand lies in a camera's picture, in pixels, or null.
 * @param {RecordingModel} model
 * @param {CameraModel} camera
 * @returns {[number, number]|null}
 */
export function pixelAt(model, camera, frame, hand, point) {
  const at = ((frame * model.hands + hand) * POINTS + point) * 2;
  const u = camera.overlay[at];
  return Number.isNaN(u) ? null : [u, camera.overlay[at + 1]];
}

/**
 * The current start and end of the timed trial: what the clinician set, else
 * what the analysis found. Either may be null.
 * @param {RecordingModel} model
 * @param {import('../types.js').Review} review
 * @returns {{start: number|null, end: number|null}}
 */
export function trialWindow(model, review) {
  const trial = model.result.task?.trial;
  return { start: review.trial_start_s ?? trial?.start ?? null, end: review.trial_end_s ?? trial?.end ?? null };
}

/**
 * Every attempt at the test found in the recording, in time order and numbered
 * from 1. `scored` marks the attempt the score is taken from: the one that shares
 * the most time with the timed trial, so the mark follows immediately when the
 * clinician moves the trial. `from` and `to` are the attempt's span; an end that was not seen
 * extends to the neighboring attempt or, without one, to that end of the recording.
 * @param {RecordingModel} model
 * @param {import('../types.js').Review} review
 * @returns {Array<import('../types.js').Attempt & {number: number, from: number, to: number, scored: boolean}>}
 */
export function attemptsOf(model, review) {
  const found = model.result.task?.attempts ?? [];
  const attempts = found.map((attempt, i) => ({
    ...attempt,
    number: i + 1,
    from: attempt.start ?? found[i - 1]?.end ?? 0,
    to: attempt.end ?? found[i + 1]?.start ?? model.duration,
    scored: false,
  }));
  const trial = trialWindow(model, review);
  if (trial.start === null && trial.end === null) return attempts;
  const [start, end] = [trial.start ?? 0, trial.end ?? model.duration];
  const shared = (attempt) => Math.min(attempt.to, end) - Math.max(attempt.from, start);
  const scored = attempts.reduce((best, attempt) => (shared(attempt) > (best ? shared(best) : 0) ? attempt : best), null);
  if (scored) scored.scored = true;
  return attempts;
}
