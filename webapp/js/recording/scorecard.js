/**
 * The score card beside the pictures: the test's own score first and largest, how
 * the test ended, the attempts when there are several, what the test counted, and
 * the clinician's own score and penalties.
 *
 * The part that shows results is filled again whenever a new analysis arrives. The
 * boxes the clinician types in (penalties, their own score) are built once and left
 * alone, so a result coming in never interrupts typing.
 */

import { h, replace } from '../dom.js';
import { formatNumber, formatSeconds, plural, trialEnding, unitFor, withUnit } from '../format.js';
import { tip, tipLines } from '../tip.js';
import { isWorse, statusNode, valueNode } from '../trust.js';
import { attemptsOf } from './model.js';

/** @typedef {import('./model.js').RecordingModel} RecordingModel */
/** @typedef {import('../types.js').Review} Review */
/** @typedef {import('../types.js').Measure} Measure */

/** The entry that states that no penalty occurred in a Functional Dexterity Test: every kind the review names, at zero. */
const NO_PENALTIES = { supination: 0, board_touch: 0, drop: 0 };

/** The time span of an attempt, as far as it was seen. */
function attemptSpan(attempt) {
  if (attempt.start === null && attempt.end === null) return 'Start and end not seen';
  if (attempt.start === null) return `Start not seen, to ${formatSeconds(attempt.end, 1)}`;
  if (attempt.end === null) return `From ${formatSeconds(attempt.start, 1)}, end not seen`;
  return `${formatSeconds(attempt.start, 1)} to ${formatSeconds(attempt.end, 1)}`;
}

/** Spread and number of repetitions behind a measure, as one line; empty when neither is known. */
export function spreadLine(measure) {
  const parts = [
    measure.spread && `middle half: ${formatNumber(measure.spread[0])} to ${withUnit(formatNumber(measure.spread[1]), measure.value.unit)}`,
    measure.n > 0 && plural(measure.n, 'repetition'),
  ].filter(Boolean);
  return parts.join(' · ');
}

/**
 * Whether an item of the quality panel repeats a reason of the score, that is, whether its text is that reason followed
 * by its request ("… the larger was taken as the patient's. Please check who did the test."). The server's note applies
 * the same rule (compare.says_again).
 */
function saysAgain(item, reason) {
  return item.text.startsWith(`${reason} `) && /^(?:please|check)\b/i.test(item.text.slice(reason.length + 1));
}

/** Replaces the reason of an unreliable or unavailable value when a request repeats that reason. */
export const WITH_THE_REQUEST = 'See the request to check it.';

/**
 * A value's reasons, minus those that a request (an item of the quality panel that asks) repeats: the request shows
 * them while it asks. An unreliable or unavailable value is shown with its first reason on one line, the reason that
 * gives it that status. If a request took that reason, a pointer to the request replaces it, so that the line never
 * shows a lesser reason.
 * @param {import('../types.js').Value} value
 * @param {{text: string}[]} asking
 */
export function unsaid(value, asking) {
  const reasons = value.reasons.filter((reason) => !asking.some((item) => saysAgain(item, reason)));
  const firstShown = value.value === null || !['measured', 'estimated'].includes(value.status);
  const taken = value.reasons.length > 0 && reasons[0] !== value.reasons[0];
  return { ...value, reasons: firstShown && taken ? [WITH_THE_REQUEST, ...reasons] : reasons };
}

/**
 * @param {object} options
 * @param {() => Review} options.getReview
 * @param {(patch: Partial<Review>) => void} options.onReview  The clinician entered something.
 * @param {(t: number) => void} options.onJump                 Go to a moment of the recording.
 * @param {() => void} options.onReread                        Read the test off the recording again.
 * @param {() => void} options.onChecks                        Go to the checks on how far the recording can be trusted.
 * @returns {{score: HTMLElement, update: (model: RecordingModel) => void}}
 */
export function createScoreCard({ getReview, onReview, onJump, onReread, onChecks }) {
  const result = h('div');
  const entry = h('div');
  // For a result older than the test rules, which the server cannot detect; the
  // Settings page refers the clinician to this button by its name. A result older than
  // the corrections has its own banner above the pictures.
  const reread = tip(h('button', { class: 'link score__reread no-print', type: 'button', onclick: onReread }, 'Read the test again'),
    'Reads the test off the recording again, with the test rules in Settings and your corrections as they are now. '
      + 'Needed after the test rules were changed.');
  const score = h('section', { class: 'score', 'aria-label': 'Test score', tabindex: -1 }, result, entry, reread);
  /** Which test and unit the typing boxes were built for; they are rebuilt only when these change. */
  let builtFor = null;

  /**
   * The attempts at the test, when the recording holds more than one: the
   * demonstration, a practice run, the timed trial. Any of them can be made the
   * one that is scored; the server then reads the test again.
   * @param {ReturnType<typeof attemptsOf>} attempts
   */
  function attemptList(attempts) {
    return h('section', { class: 'attempts', tabindex: -1, 'aria-label': 'Attempts at the test' },
      h('h3', null, `${attempts.length} attempts at the test in this recording`),
      h('ol', { class: 'attempts__list' }, attempts.map((attempt) => h('li', null, h('div', { class: 'attempts__attempt' },
        h('div', null,
          h('button', { class: 'link', type: 'button', onclick: () => onJump(attempt.from) }, attemptSpan(attempt)),
          // Who made the attempt is shown only when it was someone other than the patient, such as the examiner demonstrating.
          attempt.by === 'another person' && ', by another person',
          h('div', { class: 'muted' }, trialEnding(attempt.status), attempt.progress && ` · ${attempt.progress}`)),
        attempt.scored
          ? h('span', { class: 'tag' }, 'Scored')
          : h('button', { class: 'button button--small', type: 'button', 'aria-label': `Score this one: attempt ${attempt.number}`,
            onclick: () => {
              onReview({ trial_start_s: attempt.start, trial_end_s: attempt.end });
              // The list has been rebuilt without this button; the focus stays with the list.
              result.querySelector('.attempts').focus();
            } }, 'Score this one'))))));
  }

  /**
   * The boxes for the penalties of a Functional Dexterity Test. They stay empty,
   * and nothing is stored, until the clinician types a number or states that none
   * occurred; either creates an entry, with zero for every box left empty.
   * @param {Object<string, string>} names  The server's name for each count of the test, by its key.
   */
  function penaltyEntry(names) {
    const kinds = Object.keys(NO_PENALTIES);
    const state = h('span', { class: 'muted' });
    const boxes = kinds.map((kind) => h('input', { id: `penalty-${kind}`, class: 'input input--count', type: 'number', min: 0, max: 99, step: 1,
      onchange: (event) => enter({ ...NO_PENALTIES, ...getReview().penalties,
        [kind]: Math.min(99, Math.max(0, Math.round(Number(event.target.value)))) }) }));
    // Each button is replaced by the other when pressed; the focus goes with it.
    const none = h('button', { class: 'button button--small', type: 'button',
      onclick: () => { enter(NO_PENALTIES); back.focus(); } }, 'None occurred');
    const back = h('button', { class: 'button button--small', type: 'button',
      onclick: () => { enter(null); none.focus(); } }, 'Take the entry back');

    function show() {
      const entered = getReview().penalties;
      kinds.forEach((kind, i) => { boxes[i].value = entered ? entered[kind] : ''; });
      none.hidden = entered !== null;
      back.hidden = entered === null;
      state.textContent = entered ? 'Entered by you.' : 'Not entered yet.';
    }

    function enter(penalties) {
      onReview({ penalties });
      show();
    }

    show();
    return h('fieldset', { class: 'score__penalties' },
      h('legend', null, 'How many times you saw each'),
      // Named as in the counts above, where the server lists each kind as "penalty_<kind>".
      kinds.map((kind, i) => h('div', { class: 'field field--inline' }, boxes[i],
        h('label', { for: `penalty-${kind}` }, names[`penalty_${kind}`] ?? `penalty_${kind}`))),
      h('div', { class: 'score__penalty-actions' }, none, back, state));
  }

  /**
   * The boxes are one click away, in a disclosure; what has been entered in them is
   * listed with the counts above. A score is entered in the unit of its test, so there is no
   * box while the test is not known.
   * @param {string|null} test  The test the boxes are for.
   * @param {string} unit       The unit of that test's score.
   * @param {Object<string, string>|null} penalties  The server's names for the penalty counts when
   *   the result is a Functional Dexterity Test, which the penalties are added to; else null.
   */
  function buildEntry(test, unit, penalties) {
    const own = getReview().clinician_score;
    replace(entry, test && h('details', { class: 'disclosure score__entry' },
      tip(h('summary', null, penalties ? 'Enter penalties and your own score' : 'Enter your own score'),
        'What you enter is stored with the recording and listed with the counts. Penalties are added to the score.'),
      penalties && penaltyEntry(penalties),
      h('div', { class: 'field' },
        h('label', { for: 'own-score' }, `Your own score, from your ${unit === 's' ? 'stopwatch' : 'own count'}`),
        h('div', { class: 'field__row' },
          h('input', { id: 'own-score', class: 'input input--number', type: 'number', min: 0, step: 'any',
            // A score entered in another unit was entered for another test; it is listed above as entered, not offered here.
            value: own?.unit === unit ? own.value : '',
            onchange: (event) => onReview({ clinician_score: event.target.value === '' ? null
              : { value: Number(event.target.value), unit, method: unit === 's' ? 'stopwatch' : 'counted by hand' } }) }),
          h('span', null, unit)))));
  }

  return {
    score,
    /** @param {RecordingModel} model */
    update(model) {
      const { task, quality } = model.result;
      const review = getReview();
      // Where the reading found no test, its notes in the quality panel say why there is no score.
      const outcome = task?.outcome ?? { value: null, unit: '', status: 'unavailable',
        reasons: task ? [] : ['This recording has not been analyzed.'] };
      // A reason repeated by a request at the top of the page is left to the request while it asks.
      const asking = (quality?.items ?? []).filter((item) => item.asks);
      // The typing boxes are for the test of the result on screen. If that result
      // found no test, they are for the test the clinician chose, once the result was
      // made with that choice. A test chosen a moment ago therefore takes over, with
      // its unit, only when its own result has arrived.
      const chosen = task?.selection.clinician === review.task ? review.task : null;
      const test = task?.task ?? chosen;
      const unit = task?.outcome ? outcome.unit : test === 'BBT' ? 'blocks' : 's';
      const trial = task?.trial;
      const own = review.clinician_score;
      const attempts = attemptsOf(model, review);

      // What the test itself counted, under the server's names; a count without a
      // name is listed under its key. The clinician's own score is listed with them as
      // soon as it is entered. An own score in a different unit from this test's score
      // was entered before the test was changed, and is labeled as such.
      const names = task?.count_labels ?? {};
      const counts = Object.entries(task?.counts ?? {}).map(([key, value]) => [names[key] ?? key, valueNode(unsaid(value, asking))]);
      if (own) {
        counts.push([test && own.unit !== unit ? 'Your own score, entered for another test' : 'Your own score',
          withUnit(formatNumber(own.value), unitFor(own.value, own.unit)) + (own.method ? ` (${own.method})` : '')]);
      }

      // How the score is taken is reference information, so it goes in the hover help of the score's name.
      const rules = trial && (trial.start_rule || trial.end_rule) ? tipLines(
        // The rules are the server's phrases, some a clause and some a name, so each follows a colon.
        trial.start_rule && `Start of the timed trial: ${trial.start_rule}.`,
        trial.end_rule && `End: ${trial.end_rule}.`,
        'To move the start or the end, drag its handle on the timeline.') : null;
      const label = tip(h('span', { class: rules ? 'term' : null, tabindex: rules ? 0 : null }, task?.outcome_label ?? 'Test score'), rules);

      replace(result,
        h('h2', { class: 'score__label' }, label),
        h('div', { class: 'score__value' }, valueNode(unsaid(outcome, asking))),
        // The score's own status is not the whole story: a check that affects it has a worse status.
        quality && isWorse(quality.overall, outcome.value === null ? 'unavailable' : outcome.status)
          && tip(h('button', { class: 'link checks-pointer', type: 'button', onclick: onChecks }, 'Checks: ', statusNode(quality.overall)),
            'A check that bears on the score came out worse than the score itself. Select to read the checks.'),
        // How far the test got is in the counts below, so the line says only how it ended.
        trial && h('p', { class: 'score__ended' }, trialEnding(trial.status)),
        attempts.length > 1 && attemptList(attempts),
        h('dl', { class: 'score__counts' }, counts.map(([name, value]) => [h('dt', null, name), h('dd', null, value)])));

      if (builtFor !== `${test} ${unit}`) {
        builtFor = `${test} ${unit}`;
        buildEntry(test, unit, task?.task === 'FDT' ? names : null);
      }
    },
  };
}
