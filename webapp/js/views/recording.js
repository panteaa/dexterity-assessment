/**
 * One recording: the working view, laid out as one screen.
 *
 *   header      when it was made, the recordings before and after it, the test and
 *               hand, how far it can be trusted, and whether the last entry is saved
 *   requests    what the checks ask the clinician to look at, as slim banners
 *   top band    the videos with the tracked hand drawn on them, with the transport
 *               (play, step, speed, the clock) and the strip of the whole recording
 *               under them; beside them the score card. The 3D view is a small
 *               picture under the score card, one more picture beside the videos
 *               where the window has room, or the large picture
 *   tabs        Overview, Timeline, Measures, Range of motion, Annotations
 *   Assistant   at the right: a report and a chat about this recording
 *
 * In a window at least 1100 px wide and 620 px high the page fits the window and
 * only the pane of a tab scrolls; in a smaller one the parts are stacked and the
 * page scrolls.
 * The Assistant has its own panel from 1360 px; in a narrower window its
 * report and chat are two more tabs.
 *
 * Here the clinician checks what the software understood and corrects it: which
 * test, which hand, where the timed trial starts and ends. Every entry is stored
 * at once. For an entry the analysis reads, the server runs the quick part of the
 * analysis again, and the view reloads its results when that has finished, without
 * losing the place in the recording.
 */

import { api } from '../api.js';
import { onResize } from '../canvas.js';
import { confirmation, h, loading, notice, popover, replace, tabs } from '../dom.js';
import { STEP_LABELS, TEST_NAMES, clockNow, formatClock, formatDateTime, formatLongDate, formatSeconds, handLabel, stepProgress, testName } from '../format.js';
import { jobOf, onJobs, refreshJobs } from '../jobs.js';
import { createAnnotations } from '../recording/annotations.js';
import { createMeasures } from '../recording/measures.js';
import { createPanels } from '../recording/panels.js';
import { createPlayback } from '../recording/playback.js';
import { loadRecording, trialWindow } from '../recording/model.js';
import { createReview } from '../recording/review.js';
import { createScoreCard } from '../recording/scorecard.js';
import { createSheet } from '../recording/sheet.js';
import { ONE_SCREEN, createStage } from '../recording/stage.js';
import { createTimeline, trialStatement } from '../recording/timeline.js';
import { link } from '../router.js';
import { display } from '../store.js';
import { tip, tipLines } from '../tip.js';
import { statusNode } from '../trust.js';

/** @typedef {import('../recording/model.js').RecordingModel} RecordingModel */
/** @typedef {import('../types.js').RecordingRow} RecordingRow */

const SPEEDS = [0.25, 0.5, 1, 2];
/**
 * The Assistant and the space for the videos. In a window narrower than the first
 * width it has no panel at the side: its report and chat are tabs with the others,
 * so that two videos side by side keep about 360 px each. Up to the second width
 * the panel starts closed; from there on the videos have more than 400 px each
 * beside it, and it starts open.
 */
const ASSISTANT_SIDE = '(min-width: 1360px)';
const ASSISTANT_OPEN_PX = 1500;
/**
 * In the one-screen layout: the largest share of the height above the tabs that the videos
 * take, and the minimum height of their band in pixels, with and without the small 3D
 * view under the score.
 */
const TOP_SHARE = 0.46;
/**
 * The same share while the Timeline tab is open. The timeline needs the height more than the videos do, because its
 * event rows and a curve are read together. Both give way to the share the clinician set by dragging the divider.
 */
const TOP_SHARE_TIMELINE = 0.3;
/** The smallest and largest share of the height the divider can give the videos, and its step with the arrow keys. */
const DIVIDER = { least: 0.12, most: 0.8, step: 0.04 };
/** The share the top band may take when the score card needs more height than the videos. */
const CARD_SHARE = 0.54;
const TOP_MIN_PX = { withScene: 330, alone: 250 };
/** The smallest useful height of the small 3D view under the score card; the same figure is in app.css. */
const SCENE_MIN_PX = 88;

const STEP_STATES = {
  done: 'done',
  waiting: 'not done yet',
  outdated: 'done by an earlier version of the software',
  // Left marked as running by a program that was closed in the middle of the step.
  running: 'interrupted',
};

/**
 * Where the test came from, when the choice in the list does not say it: the list
 * names the test the software recognized, or says that it recognized none.
 */
const TEST_SOURCES = { 'folder name': ['from the folder', 'The test was taken from the name of the recording\'s folder.'] };

/** The keyboard shortcuts of the recording view, for its key. */
const SHORTCUTS = [
  ['Space', 'Play or pause'],
  ['← →', 'One frame back or forward'],
  ['Shift ← →', 'One second back or forward'],
  ['[  ]', 'Start and end of the timed trial at the playhead'],
  ['M', 'Mark this moment'],
  ['1 to 9, Z', 'In keyboard marking: mark with a kind, take the last mark back'],
];

/** The report and chat panels, where this installation has them. */
const assistant = () => import('../assistant/index.js').catch(() => null);

/** Where the playhead is relative to the timed trial, as a sentence. */
function trialPosition(t, { start, end }) {
  if (start === null && end === null) return 'No timed trial has been found or set';
  if (start !== null && t < start) return `Before the timed trial, which starts in ${formatSeconds(start - t)}`;
  if (end !== null && t > end) return `After the timed trial, which ended ${formatSeconds(t - end)} earlier`;
  if (start === null) return 'Before the end of the timed trial; its start is not set';
  return `In the timed trial, ${formatSeconds(t - start)} after its start`;
}

/**
 * @param {HTMLElement} container
 * @param {import('../router.js').Route} route
 * @param {{signal: AbortSignal, setCrumbs: Function}} context
 */
export function mount(container, route, { signal, setCrumbs }) {
  const { patient, recording: id } = route;
  const back = link.patient(patient);
  setCrumbs([{ label: 'Patients', href: link.patients() }, { label: patient, href: back }, { label: 'Recording' }]);

  const page = h('div', { class: 'page page--wide' });
  replace(container, page);
  replace(page, loading('Loading the recording…'));
  /** Undoes whatever the current screen set up; replaced each time the screen is rebuilt. */
  let tidy = () => {};

  /**
   * Ask for an analysis and show the queue's answer.
   * @param {{show: Function}} problem  Where to say that it could not be started.
   * @param {string} [from]  Run this step and every later one again; otherwise only what is missing.
   */
  async function analyze(problem, from) {
    try {
      await api.processRecording(patient, id, from);
    } catch (error) {
      if (!signal.aborted) problem.show(`The analysis could not be started. ${error.message}`, true);
    }
    refreshJobs();
  }

  /**
   * Links to the recordings before and after this one, and its position among them.
   * @param {RecordingRow[]} rows  The patient's recordings, oldest first.
   */
  function neighbors(rows) {
    const at = rows.findIndex((row) => row.id === id);
    const neighbor = (row, text, name) => tip(row
      ? h('a', { class: 'button button--small', href: link.recording(patient, row.id), 'aria-label': name }, text)
      : h('span', { class: 'button button--small', 'aria-disabled': 'true', 'aria-label': name }, text), name);
    return at >= 0 && h('nav', { class: 'recording__neighbors no-print', 'aria-label': 'Other recordings of this patient' },
      neighbor(rows[at - 1], '‹', 'Earlier recording'),
      h('span', { class: 'muted' }, `${at + 1} of ${rows.length}`),
      neighbor(rows[at + 1], '›', 'Later recording'));
  }

  /** When the recording was made, as the title of the page and in the bar at the top. */
  function title(model) {
    const started = model.result.recording.started_at;
    setCrumbs([{ label: 'Patients', href: link.patients() }, { label: patient, href: back }, { label: formatDateTime(started) }]);
    return started ? `${formatLongDate(started)}, ${formatClock(started)}` : model.result.recording.name;
  }

  /** The recording has no result yet: show the state of the analysis and still show the videos. */
  function showUnanalyzed(model, rows) {
    const { result } = model;
    const problem = confirmation();
    const status = h('div');
    const steps = Object.keys(STEP_LABELS);
    const renderStatus = () => {
      const job = jobOf(patient, id);
      const failed = Object.values(result.steps).some((step) => step.state === 'failed');
      // While the analysis runs, the queue names the step it is at. That is newer than
      // the states that came with the page: every step before it is done by then.
      const at = job?.state === 'running' ? steps.indexOf(job.step) : -1;
      const stateOf = (step, i) => {
        if (at >= 0) return i < at ? 'done' : i === at ? 'running' : 'not done yet';
        const { state, message } = result.steps[step];
        if (state === 'outdated' && result.older_than_settings) return 'done with a different reference camera than Settings now names';
        return state === 'failed' ? `failed: ${message}` : STEP_STATES[state];
      };
      replace(status,
        h('h2', null, job ? 'This recording is being analyzed' : failed ? 'The analysis of this recording failed' : 'This recording has not been analyzed yet'),
        job?.state === 'running' && h('p', null, stepProgress(job),
          job.progress > 0 && h('progress', { class: 'progress', max: 1, value: job.progress })),
        job?.state === 'queued' && h('p', null, 'It is waiting for its turn; one recording is analyzed at a time.'),
        h('ol', { class: 'steps' }, steps.map((step, i) => {
          const line = h('li', null, `${STEP_LABELS[step]}: ${stateOf(step, i)}`);
          // The technical error, for whoever investigates a failure.
          const { state, technical } = result.steps[step];
          return at < 0 && state === 'failed' && technical ? tip(line, `Technical detail: ${technical}`) : line;
        })),
        !job && h('button', { class: 'button button--primary', type: 'button', onclick: () => analyze(problem) }, failed ? 'Try again' : 'Analyze this recording'),
        problem.element);
    };
    renderStatus();

    // Preview videos may exist from an earlier, unfinished analysis. Without a
    // result their timing is not known, so they are shown as plain videos.
    const plainVideos = () => {
      const section = h('section', { class: 'card' },
        h('h2', null, 'Videos'),
        h('p', { class: 'muted' }, 'As recorded. They play in step with each other, with the hand drawn on them, once the analysis has run.'),
        h('div', { class: 'plain-videos' }, (result.recording.cameras ?? []).map((serial) => {
          const figure = h('figure', { class: 'plain-video' },
            h('video', { controls: true, muted: true, preload: 'metadata', src: api.fileUrl(patient, id, `video_${serial}.mp4`),
              onerror: () => {
                figure.remove();
                if (!section.querySelector('video')) section.remove();
              } }),
            h('figcaption', null, `Camera ${serial}`));
          return figure;
        })));
      return section;
    };

    page.className = 'page page--wide';
    replace(page,
      h('p', { class: 'print-only print-title' }, `Dexterity test results: ${patient}`),
      h('div', { class: 'recording__heading' }, h('h1', null, title(model)), neighbors(rows)),
      h('section', { class: 'card' }, status),
      result.steps.video.state === 'done' && plainVideos());

    tidy = onJobs((jobs, finished) => {
      if (finished.some((job) => job.patient === patient && job.recording === id)) start();
      else renderStatus();
    });
    refreshJobs();
  }

  /**
   * @param {RecordingModel} model
   * @param {RecordingRow[]} rows
   * @param {string} reviewer  The name set on the Settings page, stored with every change made here.
   */
  function showWorkspace(model, rows, reviewer) {
    const saved = confirmation();
    const review = createReview(patient, id, model.result.review, reviewer, {
      onSaved({ queued, read, answers }) {
        const text = `Saved at ${clockNow()}`;
        // A note, a mark, an exclusion or the clinician's own score is simply stored. A
        // change the analysis reads is read at once if the recording has been analyzed
        // as far as its hand positions, or if an analysis of it is under way; otherwise
        // it waits for the analysis the status above offers.
        saved.show(read && !queued ? `${text}. It is used when the recording is analyzed.` : text);
        annotations.confirm(text, false);
        if (queued) refreshJobs();
        if (answers) readChecks();
      },
      onFailed(error) {
        saved.show(`Not saved. ${error.message}`, true);
        annotations.confirm(`Not saved. ${error.message}`, true);
      },
    });

    function changeReview(patch) {
      review.change(patch);
      // Only what the change touches is rebuilt, so that the keyboard focus
      // is not lost from a control that has nothing to do with it.
      const touches = (...fields) => fields.some((field) => field in patch);
      if (touches('trial_start_s', 'trial_end_s', 'marks')) timeline.setData(model, review.get());
      if (touches('trial_start_s', 'trial_end_s', 'clinician_score', 'penalties')) scoreCard.update(model);
      if (touches('task', 'hand')) renderFacts();
      printSheet();
      showTime(playback.time);
    }

    const jump = (t) => {
      playback.pause();
      playback.seek(t);
    };
    const showChecks = () => {
      lower.select('overview');
      panels.quality.scrollIntoView({ block: 'nearest' });
      panels.quality.focus({ preventScroll: true });
    };
    const stage = createStage(model);
    const scoreCard = createScoreCard({ getReview: review.get, onReview: changeReview, onJump: jump,
      onReread: () => analyze(analysisProblem, 'task'), onChecks: showChecks });
    const panels = createPanels();
    const measures = createMeasures({
      onPlot(key) {
        timeline.plot(key);
        lower.select('timeline');
      },
      onRom: () => lower.select('rom'),
    });
    const annotations = createAnnotations({ patient, recording: id, getReview: review.get, onReview: changeReview, getTime: () => playback.time,
      onJump: jump, reviewer, onNote: () => printSheet(), signal });
    const sheet = createSheet(patient);
    let resumeAfterScrub = false;
    const timeline = createTimeline({
      onSeek: (t) => playback.seek(t),
      onPause: () => playback.pause(),
      onScrub(scrubbing) {
        // Dragging the playhead shows exact pictures; playback picks up again when the drag ends.
        if (scrubbing) {
          resumeAfterScrub = playback.playing;
          playback.pause();
        } else if (resumeAfterScrub) {
          playback.play();
        }
      },
      onTrial: changeReview,
      onTrialEdge: (edge) => setTrialEdge(edge),
    });

    // ---- transport ---------------------------------------------------------
    const clock = h('output', { class: 'transport__time' });
    const where = h('span', { class: 'transport__where' });
    const playButton = tip(h('button', { class: 'button button--primary transport__play', type: 'button', onclick: () => playback.toggle() }, 'Play'),
      'Play or pause. Key: Space');
    const control = (text, name, help, onclick) => tip(h('button', { class: 'button', type: 'button', 'aria-label': name, onclick }, text), help);
    const speedButtons = SPEEDS.map((speed) => tip(h('button', { class: 'segmented__button', type: 'button',
      'aria-label': `Play at ${speed} times the real speed`, onclick: () => display.set({ speed }) }, `${speed}×`),
    speed === 1 ? 'Play at the real speed.' : `Play at ${speed} times the real speed.`));

    function setTrialEdge(edge) {
      const t = Math.round(playback.time * 1000) / 1000;
      const window = trialWindow(model, review.get());
      const refuse = (text) => {
        timeline.report(text, true);
        saved.show(text, true);
      };
      if (edge === 'start' && window.end !== null && t >= window.end) {
        refuse(`The start must come before the end of the trial (${formatSeconds(window.end)}).`);
      } else if (edge === 'end' && window.start !== null && t <= window.start) {
        refuse(`The end must come after the start of the trial (${formatSeconds(window.start)}).`);
      } else {
        timeline.report('');
        changeReview({ [`trial_${edge}_s`]: t });
      }
    }

    const transport = h('div', { class: 'transport no-print', role: 'group', 'aria-label': 'Playback' },
      h('div', { class: 'transport__buttons' },
        control('−1 s', 'Back one second', 'Back one second. Key: Shift with ←', () => playback.seek(playback.time - 1)),
        control('‹', 'Back one frame', 'Back one frame. Key: ←', () => playback.step(-1)),
        playButton,
        control('›', 'Forward one frame', 'Forward one frame. Key: →', () => playback.step(1)),
        control('+1 s', 'Forward one second', 'Forward one second. Key: Shift with →', () => playback.seek(playback.time + 1))),
      h('div', { class: 'segmented', role: 'group', 'aria-label': 'Playback speed' }, speedButtons),
      tip(h('div', { class: 'transport__clock', tabindex: 0 }, clock, where), () => where.textContent),
      h('div', { class: 'transport__tools' },
        tip(h('button', { class: 'button button--small', type: 'button', onclick: () => annotations.askMark() }, 'Mark'),
          'Mark this moment with a few words. Key: M. Your marks are on the Annotations tab.'),
        popover('View', stage.options, { tipText: 'What is drawn on the videos.' }),
        popover('Key', h('div', { class: 'key' },
          h('h3', null, 'The hand on the videos'), stage.legend,
          h('h3', null, 'The timeline'), timeline.legend,
          h('h3', null, 'Keyboard'),
          h('dl', { class: 'key__shortcuts' }, SHORTCUTS.map(([keys, does]) => [h('dt', null, h('kbd', null, keys)), h('dd', null, does)]))),
        { tipText: 'What the shapes and fills on the videos and the timeline mean, and the keyboard shortcuts.' })));

    function showTime(t) {
      timeline.setTime(t);
      stage.showTime(t);
      clock.textContent = `${formatSeconds(t)} of ${formatSeconds(model.duration)}`;
      where.textContent = trialPosition(t, trialWindow(model, review.get()));
    }

    const playback = createPlayback({
      duration: model.duration,
      tracks: stage.tracks,
      onTime: showTime,
      onPlaying(playing) { playButton.textContent = playing ? 'Pause' : 'Play'; },
      onPicture: stage.showPicture,
    });

    function applySpeed() {
      const { speed } = display.get();
      playback.setSpeed(speed);
      SPEEDS.forEach((value, i) => speedButtons[i].setAttribute('aria-pressed', String(value === speed)));
    }

    // ---- header ------------------------------------------------------------
    const facts = h('div', { class: 'facts' });
    const trust = h('div', { class: 'dash__trust' });
    const status = h('div', { role: 'status' });
    const analysisProblem = confirmation();
    /** The test and the hand as the header names them, for the printed sheet. */
    let named = { test: '', hand: '' };

    function renderFacts() {
      const { result } = model;
      const current = review.get();
      const task = result.task;
      const side = result.tested_hand?.side;
      const sideKnown = side === 'left' || side === 'right';
      // What the software itself found is kept in view when the clinician has overruled it.
      const seenTest = task?.selection.detected;
      const seenSide = result.tested_hand?.detected_side;
      // The lists are rebuilt below; whichever of them had the focus gets it back.
      const focused = facts.contains(document.activeElement) ? document.activeElement.id : '';
      // The source of a choice is shown in a word or two; the full sentence is in the hover help.
      const choice = (name, label, value, options, source, help, onchange) => h('div', { class: 'fact' },
        h('label', { class: 'fact__label', for: name }, label),
        tip(h('select', { id: name, class: 'input input--small', onchange: (event) => onchange(event.target.value || null) },
          options.map(([key, text]) => h('option', { value: key, selected: key === (value ?? '') }, text))), help),
        source && tip(h('span', { class: 'fact__source' }, source[0]), source[1]));

      // The first entry of each list is the software's own pick, marked "(automatic)";
      // choosing it hands the decision back to the software. The other choices follow.
      // The software's pick is among them only when the clinician chose it themselves,
      // or when the software asks for it to be confirmed (below).
      const AUTOMATIC = ' (automatic)';
      const pickedTest = current.task ? seenTest : task?.task;
      const pickedSide = current.hand ? seenSide : side;
      const handPicked = pickedSide === 'left' || pickedSide === 'right';
      // Where the software asks for the test or the hand to be confirmed, its own pick
      // is offered a second time, to be chosen as the clinician's answer.
      const asked = (key) => (result.quality?.items ?? []).some((item) => item.key === key && item.asks);
      const entries = (all, picked, mine, asking) => all.filter(([key]) => key !== picked || key === mine || asking)
        .map(([key, text]) => [key, key === picked && key !== mine ? `${text} (confirm)` : text]);
      const tests = [['', pickedTest ? testName(pickedTest) + AUTOMATIC : 'Not recognized'],
        ...entries(Object.entries(TEST_NAMES), pickedTest, current.task, asked('task'))];
      const hands = [['', handPicked ? handLabel(pickedSide) + AUTOMATIC : handLabel(pickedSide)],
        ...entries([['left', 'Left hand'], ['right', 'Right hand']], handPicked ? pickedSide : null, current.hand, asked('side'))];
      const shown = (options, value) => options.find(([key]) => key === (value ?? ''))[1].replace(AUTOMATIC, '');
      named = { test: shown(tests, current.task), hand: shown(hands, current.hand) };
      replace(facts,
        choice('review-test', 'Test', current.task, tests,
          current.task
            ? ['set by you', seenTest && seenTest !== current.task ? `You chose the test; the software recognized the ${testName(seenTest)}.`
              : 'You chose the test.']
            : TEST_SOURCES[task?.selection.source],
          'Which test the recording shows. "Automatic" is what the software recognized; choose another to correct it, which reads the test again.',
          (value) => changeReview({ task: value })),
        choice('review-hand', 'Hand', current.hand, hands,
          current.hand
            ? ['set by you', seenSide && seenSide !== current.hand ? `You chose the hand; the software took it for a ${seenSide} hand.` : 'You chose the hand.']
            : sideKnown ? null : side ? ['side unclear', 'The software could not tell left from right.'] : ['none found', 'No hand was found in the recording.'],
          'Which hand did the test. "Automatic" is the hand the software found; choose the other to correct it, which reads the test again.',
          (value) => changeReview({ hand: value })));
      if (focused) document.getElementById(focused).focus();
    }

    /** How far the recording as a whole can be trusted, in the header; selecting it leads to the checks. */
    function renderTrust() {
      const report = model.result.quality;
      const limits = (report?.items ?? []).filter((item) => item.affects_score && item.status === report.overall && item.status !== 'measured');
      replace(trust, report && tip(h('button', { class: 'trust-chip', type: 'button', onclick: showChecks }, 'Trust: ', statusNode(report.overall)),
        tipLines('How far this recording can be trusted overall: the worst of the score\'s own status and of the checks that bear on the score.',
          limits.slice(0, 2).map((item) => `${item.label}: ${item.text}`), 'Select to read the checks.')));
      // The chip's own hover help says more than the status inside it would.
      trust.querySelector('.status')?.removeAttribute('data-tip');
    }

    function renderStatus() {
      const job = jobOf(patient, id);
      const { state, steps, older_than_review: older } = model.result;
      const again = (text) => h('button', { class: 'button button--small', type: 'button', onclick: () => analyze(analysisProblem) }, text);
      const failed = Object.entries(steps).find(([, step]) => step.state === 'failed');
      replace(status,
        // While the recording is queued, being analyzed, failed or not up to date, a banner below replaces this one.
        !job && state === 'ready' && older && h('p', { class: 'banner banner--slim' },
          'These results were computed before the latest change to the test, hand, trial times or penalties. ',
          h('button', { class: 'button button--small', type: 'button', onclick: () => analyze(analysisProblem, 'task') }, 'Read the test again')),
        job?.state === 'running' && h('p', { class: 'banner banner--slim' },
          `The analysis is being updated: ${stepProgress(job).toLowerCase()}. The results below are from before the change.`),
        job?.state === 'queued' && h('p', { class: 'banner banner--slim' }, 'This recording is waiting for its turn to be analyzed again. The results below are from before the change.'),
        !job && state === 'failed' && tip(h('p', { class: 'banner banner--slim banner--problem' },
          `The last analysis failed (${STEP_LABELS[failed[0]].toLowerCase()}: ${failed[1].message}). The results below are from the analysis before it. `, again('Try again')),
        failed[1].technical ? `Technical detail: ${failed[1].technical}` : ''),
        !job && state === 'outdated' && h('p', { class: 'banner banner--slim' },
          model.result.older_than_settings
            ? 'These results were computed with a different reference camera than the one chosen in Settings. '
            : 'These results were made by an earlier version of the software. ', again('Analyze again')),
        !job && state === 'waiting' && h('p', { class: 'banner banner--slim' }, 'The analysis of this recording is not complete. ', again('Analyze')),
        analysisProblem.element);
    }

    function printSheet() {
      sheet.update({ model, review: review.get(), note: annotations.noteText(), ...named, trial: trialStatement(model, review.get()) });
    }

    function applyModel() {
      stage.setModel(model);
      timeline.setData(model, review.get());
      scoreCard.update(model);
      panels.update(model);
      measures.update(model);
      renderFacts();
      renderTrust();
      renderStatus();
      printSheet();
      showTime(playback.time);
      arrangeTop();
    }

    /**
     * Read the checks again from the server. It immediately stops asking what a saved
     * choice answers (the hand, the test), but reads the test again with that choice
     * only after a while; the rest of the result stays as it is until then.
     */
    let checksRead = 0;
    async function readChecks() {
      const asked = ++checksRead;
      try {
        const { quality } = await api.recording(patient, id, signal);
        // A newer read, or the new results, may have come in meanwhile.
        if (asked !== checksRead || !quality) return;
        model.result.quality = quality;
        panels.update(model);
        scoreCard.update(model);
        renderTrust();
        printSheet();
      } catch {
        // The checks stay as they were until the new results come in. Leaving the page
        // stops the read, and a server that cannot be reached is reported by the next save.
      }
    }

    async function reload() {
      const asked = ++checksRead;
      let next;
      try {
        next = await loadRecording(patient, id, signal);
      } catch (error) {
        if (!signal.aborted) analysisProblem.show(`The new results could not be loaded. ${error.message}`, true);
        return;
      }
      if (signal.aborted) return;
      // The panes are built around the cameras; if those changed, build the screen again.
      if (next.cameras.map((camera) => camera.videoUrl).join() !== model.cameras.map((camera) => camera.videoUrl).join()) {
        start();
        return;
      }
      model = next;
      applyModel();
      // A change saved while these results were loading may answer one of their requests.
      if (asked !== checksRead) readChecks();
    }

    // ---- the tabs under the strip ---------------------------------------------
    const overview = h('div', { class: 'overview' }, measures.tiles, panels.quality);
    const fixed = (key, label, help, content) => ({ key, label, tip: help, keep: true, render: (pane) => { pane.append(content); } });
    const lower = tabs({
      id: 'recording',
      label: 'What to look at',
      // A link may name the tab to open at; otherwise the one last used.
      selected: route.query.show === 'checks' ? 'overview' : route.query.measure ? 'measures' : route.query.tab,
      items: [
        fixed('overview', 'Overview', 'The headline measures, and how far the recording can be trusted.', overview),
        fixed('timeline', 'Timeline', 'Everything against time: the events, the cycles, the tracking, and the curves you choose.', timeline.element),
        fixed('measures', 'Measures', 'Every measure of the recording, by group.', measures.all),
        fixed('rom', 'Range of motion', 'How far each joint of the hand moved.', measures.rom),
        fixed('annotations', 'Annotations', 'Your marks, your note, and whether the recording takes part in comparisons.', annotations.element),
        // The Assistant's two panels, in a window too narrow to have them at the side.
        { key: 'report', label: 'Report', tip: 'A written report on this recording.', keep: true, hidden: true, render: () => {} },
        { key: 'chat', label: 'Chat', tip: 'Ask about this recording.', keep: true, hidden: true, render: () => {} },
      ],
    });
    lower.element.classList.add('dash__lower');

    /** Go to a measure by its key, wherever the page shows it: the score card, the Measures tab or the Range of motion tab. */
    function showMeasure(key) {
      if (key === 'score' || key === 'clinician_score' || key.startsWith('count.')) {
        scoreCard.score.scrollIntoView({ block: 'nearest' });
        scoreCard.score.focus({ preventScroll: true });
        return;
      }
      const tab = measures.locate(key);
      if (!tab) return;
      lower.select(tab);
      measures.highlight(key);
    }

    /** A time or a measure in a sentence of the report or the chat was selected. */
    function onRef(ref) {
      if (ref.recording && ref.recording !== id) {
        location.hash = link.recording(patient, ref.recording, { t: ref.t, measure: ref.measure });
        return;
      }
      if (typeof ref.t === 'number') jump(ref.t);
      if (ref.measure) showMeasure(ref.measure);
    }

    // ---- the Assistant -------------------------------------------------------
    const oneScreen = window.matchMedia(ONE_SCREEN);
    const roomAtSide = window.matchMedia(ASSISTANT_SIDE);
    const side = h('aside', { class: 'dash__assistant no-print', 'aria-label': 'Assistant', hidden: true });
    const assistantButton = tip(h('button', { class: 'button button--small dash__assistant-toggle', type: 'button', hidden: true,
      onclick: () => display.set({ assistantOpen: !assistantOpen() }) }, 'Assistant'),
    'Show or hide the Assistant: a report and a chat about this recording.');
    /** The two panels and the tabs that hold them at the side, once the Assistant has loaded. */
    let helper = null;

    /** Whether the Assistant is open at the side; until the clinician chooses, the width of the window decides. */
    function assistantOpen() {
      return display.get().assistantOpen ?? window.innerWidth >= ASSISTANT_OPEN_PX;
    }

    /** Put the Assistant where the window has room for it: at the side, or as two more tabs. */
    function placeAssistant() {
      if (!helper) return;
      const atSide = oneScreen.matches && roomAtSide.matches;
      for (const key of ['report', 'chat']) {
        // Moved only when its place changes: re-inserting a panel where it already is would scroll it back to its top.
        const place = atSide ? helper.tabs.pane(key) : lower.pane(key);
        if (helper[key].element.parentElement !== place) place.append(helper[key].element);
        lower.show(key, !atSide);
      }
      assistantButton.hidden = !atSide;
      assistantButton.setAttribute('aria-pressed', String(assistantOpen()));
      side.hidden = !atSide || !assistantOpen();
      dash.dataset.assistant = side.hidden ? 'closed' : 'open';
    }

    assistant().then((module) => {
      if (!module || signal.aborted) return;
      const scope = { patient, recordings: () => [id], onRef, signal, showScope: false };
      const sideTabs = tabs({
        id: 'recording-assistant',
        label: 'Assistant',
        items: [
          { key: 'report', label: 'Report', tip: 'A written report on this recording, from its results.', keep: true, render: () => {} },
          { key: 'chat', label: 'Chat', tip: 'Ask about this recording. The answers come from its results only.', keep: true, render: () => {} },
        ],
      });
      helper = { tabs: sideTabs, report: module.createReportPanel(scope), chat: module.createChatPanel({ ...scope, onFocus: (focus) => focus?.measures?.[0] && showMeasure(focus.measures[0]) }) };
      replace(side,
        h('div', { class: 'dash__assistant-head' }, h('h2', null, 'Assistant'),
          tip(h('button', { class: 'button button--small', type: 'button', 'aria-label': 'Close the Assistant',
            onclick: () => {
              display.set({ assistantOpen: false });
              assistantButton.focus();
            } }, 'Close'), 'Close the Assistant. It opens again from the top of the page.')),
        sideTabs.element);
      placeAssistant();
    });

    function onKey(event) {
      const target = /** @type {HTMLElement} */ (event.target);
      if (event.ctrlKey || event.metaKey || event.altKey || document.querySelector('dialog[open]')) return;
      // Typing in a box, or choosing from a list, must not move the recording.
      if (['INPUT', 'TEXTAREA', 'SELECT'].includes(target.tagName) || target.isContentEditable) return;
      if (event.key === ' ') {
        // On a button or link, Space already presses it.
        if (['BUTTON', 'A', 'SUMMARY'].includes(target.tagName)) return;
        playback.toggle();
      } else if (event.key === 'ArrowLeft' || event.key === 'ArrowRight') {
        // On a row of tabs the arrows move between the tabs.
        if (target.getAttribute?.('role') === 'tab') return;
        const direction = event.key === 'ArrowLeft' ? -1 : 1;
        if (event.shiftKey) playback.seek(playback.time + direction);
        else playback.step(direction);
      } else if (event.key === '[') {
        setTrialEdge('start');
      } else if (event.key === ']') {
        setTrialEdge('end');
      } else if (event.key === 'm' || event.key === 'M') {
        annotations.askMark();
      } else if (!annotations.onKey(event)) {
        return;
      }
      event.preventDefault();
    }
    document.addEventListener('keydown', onKey);

    const stopJobs = onJobs((jobs, finished) => {
      if (finished.some((job) => job.patient === patient && job.recording === id)) reload();
      else renderStatus();
    });
    // ---- the top band ---------------------------------------------------------
    const beside = h('div', { class: 'dash__side' }, scoreCard.score, stage.scene);
    const top = h('div', { class: 'dash__top' }, stage.element, transport, timeline.strip, beside);
    // The divider between the top band and the tabs in the one-screen layout: dragging it sets how the height is shared, and that is remembered.
    const divider = tip(h('div', { class: 'dash__divider no-print', role: 'separator', tabindex: 0, 'aria-orientation': 'horizontal',
      'aria-label': 'Height of the videos' }),
    'Drag to give the videos or the tabs under them more height. Double-click to set it back.');
    const main = h('div', { class: 'dash__main' }, top, divider, lower.element);
    /** The share being dragged to, before it is stored. */
    let draggedShare = null;

    /**
     * In the one-screen layout the top band is as tall as the videos need at their
     * width, up to a share of the page; the tabs take the rest. Where the page
     * scrolls, every part has its own height.
     */
    function arrangeTop() {
      if (!oneScreen.matches) {
        top.style.height = '';
        stage.fit(null);
        return;
      }
      // The transport and the strip are under the videos, in the same column.
      const under = transport.offsetHeight + timeline.strip.offsetHeight + 2 * parseFloat(getComputedStyle(top).rowGap || '0');
      const { sceneLarge } = display.get();
      const chosen = draggedShare ?? display.get().topShare;
      const onTimeline = lower.selected() === 'timeline';
      if (typeof chosen === 'number') {
        // The clinician's own share is used as it is, within limits that keep both parts usable.
        const height = Math.round((main.clientHeight - under) * chosen) + under;
        top.style.height = `${height}px`;
        stage.fit(height - under);
        divider.setAttribute('aria-valuenow', String(Math.round(chosen * 100)));
        return;
      }
      divider.removeAttribute('aria-valuenow');
      // With the timeline open the small 3D view gives up height before the rows of the timeline do.
      const least = !sceneLarge && !onTimeline ? TOP_MIN_PX.withScene : TOP_MIN_PX.alone;
      const roomFor = (share) => Math.max(least, Math.round((main.clientHeight - under) * share) + under);
      const most = roomFor(onTimeline ? TOP_SHARE_TIMELINE : TOP_SHARE);
      if (onTimeline) {
        top.style.height = `${Math.max(least, Math.min(most, stage.fit(most - under) + under))}px`;
        return;
      }
      // The band grows a little past what the videos take where the score card would otherwise scroll for its last
      // few lines above the small 3D view (the Box and Blocks card on a short window).
      const card = scoreCard.score;
      const needed = card.scrollHeight + (card.offsetHeight - card.clientHeight)
        + (!sceneLarge ? SCENE_MIN_PX + parseFloat(getComputedStyle(beside).rowGap || '0') : 0);
      top.style.height = `${Math.max(least, stage.fit(most - under) + under, Math.min(roomFor(CARD_SHARE), needed))}px`;
    }

    const stopDisplay = display.subscribe(() => {
      applySpeed();
      placeAssistant();
      arrangeTop();
    });
    const stopArranging = [main, transport, timeline.strip].map((part) => onResize(part, arrangeTop));
    // The timeline lays out its rows for the height of its tab.
    stopArranging.push(onResize(lower.pane('timeline'), () => timeline.fit()));

    /** The share of the height above the tabs that puts the divider at this height of the window. */
    function shareAt(clientY) {
      const under = transport.offsetHeight + timeline.strip.offsetHeight + 2 * parseFloat(getComputedStyle(top).rowGap || '0');
      const share = (clientY - main.getBoundingClientRect().top - under) / Math.max(1, main.clientHeight - under);
      return Math.min(DIVIDER.most, Math.max(DIVIDER.least, share));
    }
    divider.addEventListener('pointerdown', (event) => {
      if (event.button !== 0) return;
      event.preventDefault();
      divider.setPointerCapture(event.pointerId);
      const move = (moved) => {
        draggedShare = shareAt(moved.clientY);
        arrangeTop();
      };
      const done = () => {
        divider.removeEventListener('pointermove', move);
        if (draggedShare === null) return;
        const share = Math.round(draggedShare * 1000) / 1000;
        draggedShare = null;
        display.set({ topShare: share });
      };
      divider.addEventListener('pointermove', move);
      divider.addEventListener('pointerup', done, { once: true });
      divider.addEventListener('pointercancel', done, { once: true });
    });
    divider.addEventListener('dblclick', () => display.set({ topShare: null }));
    divider.addEventListener('keydown', (event) => {
      const by = { ArrowUp: -DIVIDER.step, ArrowDown: DIVIDER.step }[event.key];
      if (event.key === 'Home' || event.key === 'Enter') display.set({ topShare: null });
      else if (by) display.set({ topShare: shareAt(divider.getBoundingClientRect().top + by * main.clientHeight) });
      else return;
      event.preventDefault();
      event.stopPropagation();
    });
    // Opening the entry of the clinician's own score makes the card taller without changing its box.
    scoreCard.score.addEventListener('toggle', arrangeTop, true);
    const onScreen = () => {
      placeAssistant();
      arrangeTop();
    };
    oneScreen.addEventListener('change', onScreen);
    roomAtSide.addEventListener('change', onScreen);
    applySpeed();

    const dash = h('div', { class: 'dash', dataset: { assistant: 'closed' } },
      h('header', { class: 'dash__header' },
        h('h1', { class: 'dash__title' }, title(model)),
        neighbors(rows),
        facts, trust,
        h('div', { class: 'dash__saved fact--saved' }, saved.element),
        assistantButton),
      // Under the test and hand, which they are mostly about.
      h('div', { class: 'dash__notices' }, panels.asks, status),
      main,
      side);
    page.className = 'page page--dash';
    replace(page, dash, sheet.element);
    applyModel();
    // Open on the first moment every camera has a picture, unless a link names another; the cameras did not start together.
    const asked = Number(route.query.t);
    playback.seek(route.query.t && Number.isFinite(asked) ? asked : Math.max(0, ...stage.tracks.map((track) => track.times[0] ?? 0)));
    refreshJobs();
    if (route.query.show === 'checks') showChecks();
    if (route.query.measure) showMeasure(route.query.measure);

    tidy = () => {
      // First, while the rest of the view still exists: it may store a note.
      annotations.destroy();
      document.removeEventListener('keydown', onKey);
      oneScreen.removeEventListener('change', onScreen);
      roomAtSide.removeEventListener('change', onScreen);
      stopArranging.forEach((stop) => stop());
      stopJobs();
      stopDisplay();
      playback.destroy();
      timeline.destroy();
      stage.destroy();
      lower.destroy();
      helper?.tabs.destroy();
    };
  }

  async function start() {
    tidy();
    tidy = () => {};
    let model;
    let rows;
    let settings;
    try {
      [model, rows, settings] = await Promise.all([
        loadRecording(patient, id, signal),
        // The list of the patient's recordings only feeds the earlier/later links.
        api.patient(patient, signal).then((answer) => answer.recordings, () => []),
        api.settings(signal),
      ]);
    } catch (error) {
      if (signal.aborted) return;
      page.className = 'page page--wide';
      replace(page, notice('This recording could not be loaded', error.message,
        h('a', { class: 'button', href: back }, 'Back to the recordings')));
      return;
    }
    if (signal.aborted) return;
    if (model.result.cameras) showWorkspace(model, rows, settings.reviewer);
    else showUnanalyzed(model, rows);
  }

  start();
  return () => tidy();
}
