/**
 * One clock for the whole recording view.
 *
 * The clock counts seconds on the recording's own timeline. Each camera's preview
 * video holds one picture per camera frame at a fixed nominal rate, while the
 * frames themselves were taken at slightly uneven moments, starting at a different
 * moment for each camera and with different frames lost. The table of true picture
 * times (`times`) connects the two:
 *
 *   paused or stepping   each video is put exactly on the picture taken nearest to
 *                        the clock's time;
 *   playing              each video plays by itself, and its speed is nudged so that
 *                        it stays on that picture, within a frame or two.
 *
 * The browser reports which picture a video is actually showing; that number, not
 * the clock, decides which hand overlay is drawn on it (see stage.js).
 */

import { frameAt } from './model.js';

/** Further from the clock than this many pictures, a playing video jumps instead of adjusting its speed. */
const JUMP_FRAMES = 6;
/** Ahead of the clock by more than this many pictures, a playing video waits for it. */
const WAIT_FRAMES = 2;
/** A playing video closes its distance to the clock over about this many seconds. */
const CATCH_UP_S = 0.35;
/** Length of one step when there is no video to step through. */
const STEP_WITHOUT_VIDEO_S = 1 / 60;

/**
 * @typedef {object} Track  One camera's video and what is known about its timing.
 * @property {HTMLVideoElement} video
 * @property {Float64Array} times  True time of every picture.
 * @property {number} fps          Nominal rate of the video file.
 */

/**
 * @param {object} options
 * @param {number} options.duration            Length of the recording in seconds.
 * @param {Track[]} options.tracks             The first one is stepped through by "one frame".
 * @param {(time: number) => void} options.onTime        The clock moved.
 * @param {(playing: boolean) => void} options.onPlaying Playback started or stopped.
 * @param {(track: number, frame: number) => void} options.onPicture
 *   A video shows a new picture; frame is -1 when the camera has no picture for this moment.
 */
export function createPlayback({ duration, tracks, onTime, onPlaying, onPicture }) {
  let time = 0;
  let playing = false;
  let speed = 1;
  let animation = 0;
  let lastTick = 0;
  let destroyed = false;

  const states = tracks.map((track, index) => ({
    ...track,
    index,
    /** Picture wanted while paused; -1 when the camera has none for this moment. */
    wanted: -1,
    /** Pictures of video per second of recording, as a fraction of the nominal rate. */
    pace: track.times.length > 1
      ? (track.times.length - 1) / ((track.times[track.times.length - 1] - track.times[0]) * track.fps)
      : 1,
    failed: false,
  }));

  /** Position of the clock among a camera's pictures, as a fraction between two of them; null outside. */
  function pictureIndex(state, t) {
    const frame = frameAt(state.times, t);
    if (frame < 0) return null;
    const other = t >= state.times[frame] ? Math.min(frame + 1, state.times.length - 1) : Math.max(frame - 1, 0);
    if (other === frame) return frame;
    return frame + ((t - state.times[frame]) / (state.times[other] - state.times[frame])) * (other - frame);
  }

  /** A moment in the middle of the interval a picture is on screen, so that rounding cannot land on its neighbor. */
  const videoTimeOf = (state, picture) => (picture + 0.5) / state.fps;

  /** The picture a video is on, from its position in the file. */
  const pictureOf = (state) => Math.min(state.times.length - 1, Math.floor(state.video.currentTime * state.fps));

  /**
   * Put a paused video on the picture that belongs to the clock's time.
   * @param {boolean} [afterPlaying] The video has just stopped playing. What it shows
   *   may then be one picture behind where its position says it is, so it is sent to
   *   the picture again even if it seems to be there.
   */
  function showExactly(state, afterPlaying = false) {
    const frame = frameAt(state.times, time);
    state.wanted = frame;
    if (frame < 0) {
      onPicture(state.index, -1);
      return;
    }
    // A seek asked for while another is under way would restart it; the "seeked"
    // handler below applies the newest request once the video is free.
    if (state.video.seeking) return;
    if (pictureOf(state) === frame && !afterPlaying) onPicture(state.index, frame);
    else state.video.currentTime = videoTimeOf(state, frame);
  }

  function keepInStep(state) {
    const { video } = state;
    const target = pictureIndex(state, time);
    if (target === null) {
      // Before this camera started or after it stopped.
      if (!video.paused) video.pause();
      onPicture(state.index, -1);
      return;
    }
    const ahead = video.currentTime * state.fps - (target + 0.5);
    if (Math.abs(ahead) > JUMP_FRAMES) {
      // The clock was moved, or the video stalled: go straight to the right picture.
      if (!video.seeking) video.currentTime = videoTimeOf(state, target);
      return;
    }
    if (ahead > WAIT_FRAMES) {
      // The camera lost frames here, so the video has nothing for this stretch of time.
      if (!video.paused) video.pause();
      return;
    }
    const base = speed * state.pace;
    const rate = Math.min(1.5 * base, Math.max(0.5 * base, base - ahead / (CATCH_UP_S * state.fps)));
    if (Math.abs(video.playbackRate - rate) > 0.005) video.playbackRate = rate;
    if (video.paused && ahead < 0.5) {
      video.play().catch((error) => {
        // Pausing while the browser is still starting playback rejects with
        // AbortError; that is expected. Anything else means this video cannot play.
        if (error.name !== 'AbortError') state.failed = true;
      });
    }
  }

  /** A video that is still fetching or decoding; the clock waits for it rather than run ahead. */
  function notReady(state) {
    const { video } = state;
    if (state.failed || pictureIndex(state, time) === null) return false;
    const nearEnd = video.currentTime > video.duration - 0.1;
    return video.seeking || (video.readyState < HTMLMediaElement.HAVE_FUTURE_DATA && !nearEnd);
  }

  function tick(now) {
    // A long pause between ticks (a busy page, a sleeping laptop) must not throw the clock forward.
    const elapsed = Math.min((now - lastTick) / 1000, 0.1);
    lastTick = now;
    if (!states.some(notReady)) time = Math.min(duration, time + elapsed * speed);
    for (const state of states) if (!state.failed) keepInStep(state);
    onTime(time);
    if (time >= duration) pause();
    else animation = requestAnimationFrame(tick);
  }

  function pause() {
    if (!playing) return;
    playing = false;
    cancelAnimationFrame(animation);
    for (const state of states) {
      state.video.pause();
      showExactly(state, true);
    }
    onPlaying(false);
  }

  function play() {
    if (playing || destroyed) return;
    if (time >= duration) time = 0;
    playing = true;
    lastTick = performance.now();
    animation = requestAnimationFrame(tick);
    onPlaying(true);
  }

  function seek(t) {
    time = Math.min(duration, Math.max(0, t));
    if (!playing) for (const state of states) showExactly(state);
    onTime(time);
  }

  for (const state of states) {
    const { video } = state;
    video.addEventListener('seeked', () => {
      if (playing || state.wanted < 0) return;
      // The picture this seek arrived at is drawn before moving on, so that dragging
      // the playhead shows pictures on the way and not only the last one.
      const frame = pictureOf(state);
      onPicture(state.index, frame);
      if (frame !== state.wanted) video.currentTime = videoTimeOf(state, state.wanted);
    });
    video.addEventListener('loadeddata', () => { if (!playing) showExactly(state); });
    video.addEventListener('error', () => { state.failed = true; });

    // The browser calls this for every picture it puts on screen, with the
    // picture's own time in the video file. While playing it is the only source of
    // pictures. While paused it confirms what was drawn when the seek ended; a
    // report about a picture the video has already left is ignored.
    const presented = (now, metadata) => {
      if (destroyed) return;
      const frame = Math.min(state.times.length - 1, Math.round(metadata.mediaTime * state.fps));
      const current = playing
        ? pictureIndex(state, time) !== null
        : state.wanted >= 0 && !video.seeking && frame === pictureOf(state);
      if (current) onPicture(state.index, frame);
      video.requestVideoFrameCallback(presented);
    };
    video.requestVideoFrameCallback(presented);
  }

  // A hidden page gets no animation ticks, so the videos would run on without the clock.
  const whenHidden = () => { if (document.hidden) pause(); };
  document.addEventListener('visibilitychange', whenHidden);

  return {
    get time() { return time; },
    get playing() { return playing; },
    get speed() { return speed; },
    play,
    pause,
    toggle: () => (playing ? pause() : play()),
    seek,
    /** @param {number} value Fraction of real speed. */
    setSpeed(value) { speed = value; },
    /** Move by whole pictures of the first camera, and stop there. @param {number} count Negative steps back. */
    step(count) {
      pause();
      const first = states[0];
      if (!first) {
        seek(time + count * STEP_WITHOUT_VIDEO_S);
        return;
      }
      const last = first.times.length - 1;
      // Outside the first camera's span, stepping starts from its nearest end.
      const here = frameAt(first.times, time);
      const from = here >= 0 ? here : time < first.times[0] ? 0 : last;
      seek(first.times[Math.min(last, Math.max(0, from + count))]);
    },
    destroy() {
      destroyed = true;
      cancelAnimationFrame(animation);
      document.removeEventListener('visibilitychange', whenHidden);
      for (const state of states) state.video.pause();
    },
  };
}
