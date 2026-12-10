/**
 * One patient, as a dashboard with tabs.
 *
 *   Recordings  every recording by day, with its score or the state of its analysis
 *   Overview    test and hand by visit day: the scores at a glance
 *   Trends      the score and chosen measures over time
 *   Compare     recordings side by side, measure by measure
 *   Report      a note about recordings, to edit, copy or print
 *   Chat        questions about recordings, answered from their results
 *
 * One selection of recordings, the scope, is shared by all tabs and shown in one
 * line above them. Recordings are put in scope with the boxes of the list or the
 * cells of the overview. With nothing selected the scope is every up-to-date
 * recording of the test and hand recorded last, which is what a clinician most
 * often wants to see after a visit. The tab, the scope and the filters of the list
 * are kept in the address.
 */

import { api } from '../api.js';
import { createChatPanel, createReportPanel } from '../assistant/index.js';
import { h, loading, notice, oneLine, replace, tabs } from '../dom.js';
import { STEP_LABELS, capitalize, dayKey, formatClock, formatLongDate, handLabel, lowerFirst, naturalCompare, plural, stepProgress, testName,
  trialEnding } from '../format.js';
import { jobOf, onJobs, refreshJobs } from '../jobs.js';
import { dashboard, idsIn } from '../patient/address.js';
import { overviewGrid } from '../patient/overview.js';
import { rowKeys } from '../patient/measures.js';
import { describe, hasResult, latestSeries, needsAnalysis, scoreOf, selectable, testOf } from '../patient/rows.js';
import { trendsTab } from '../patient/trends.js';
import { link } from '../router.js';
import { display } from '../store.js';
import { tip } from '../tip.js';
import { isWorse, statusNode, valueNode } from '../trust.js';
import { compareTab } from './compare.js';

/** @typedef {import('../types.js').RecordingRow} RecordingRow */

const TABS = ['recordings', 'overview', 'trends', 'compare', 'report', 'chat'];

const DEFAULT_SCOPE = 'Nothing is selected, so the tabs show every up-to-date recording of the test and hand recorded last. '
  + 'Check recordings in the list, or click scores in the overview, to choose others.';

function select(id, label, options, value, onchange) {
  return h('div', { class: 'field field--inline' },
    h('label', { for: id }, label),
    h('select', { id, class: 'input', onchange: (event) => onchange(event.target.value) },
      options.map(([key, text]) => h('option', { value: key, selected: key === value }, text))));
}

/**
 * @param {HTMLElement} container
 * @param {import('../router.js').Route} route
 * @param {{signal: AbortSignal, setCrumbs: Function}} context
 */
export function mount(container, route, { signal, setCrumbs }) {
  const patient = route.patient;
  setCrumbs([{ label: 'Patients', href: link.patients() }, { label: patient }]);

  const filters = { test: route.query.test ?? '', hand: route.query.hand ?? '' };
  /** The recordings chosen; empty while the scope is the default one. An address may name some to begin with. */
  const selected = new Set(idsIn(location.hash));
  /** Measures an answer or a report pointed at: Trends and Compare show and mark them. */
  let lit = new Set();
  /** Recordings an answer was about: the list and the overview mark them. */
  let litRecordings = new Set();
  /** @type {RecordingRow[]|null}  In time order. */
  let rows = null;
  let tabset = null;
  /** Redraws the open tab after the recordings were reloaded, and shows a changed scope in it. */
  let redraw = () => {};
  let showScope = () => {};
  /** The report and chat panels, made when their tabs are first opened. */
  const panels = {};
  /** The server's comparison of a scope, cached by its recordings, so that Trends and Compare ask only once. */
  const comparisons = new Map();

  const page = h('div', { class: 'page patient' });
  const head = h('p', { class: 'muted' });
  const scopeLine = h('div', { class: 'patient__scope' });
  const problem = h('p', { class: 'banner banner--problem', role: 'alert', hidden: true });
  const body = h('div');
  replace(container, page);
  replace(page, h('div', { class: 'page__head' }, h('h1', null, patient), head), problem, body);
  replace(body, loading('Loading the recordings…'));

  /** The recordings in scope, in time order: those chosen, else the default series. */
  function scope() {
    return selected.size > 0 ? rows.filter((row) => selected.has(row.id)) : latestSeries(patient, rows);
  }
  const scopeIds = () => (rows ? scope().map((row) => row.id) : []);

  function comparison() {
    const ids = scopeIds();
    const key = ids.join('\n');
    if (!comparisons.has(key)) {
      const asked = api.compare(patient, ids, signal);
      comparisons.set(key, asked);
      // A refusal is not cached: the next request asks again, since the recording may have been analyzed by then.
      asked.catch(() => comparisons.delete(key));
    }
    return comparisons.get(key);
  }

  /** Keep the address in step with what is shown; replaceState does not reload the view. */
  function syncAddress() {
    history.replaceState(null, '', dashboard(patient, { tab: tabset?.selected(), ids: rows.filter((row) => selected.has(row.id)).map((row) => row.id), ...filters }));
  }

  function renderScope() {
    const inScope = scope();
    replace(scopeLine,
      h('span', { class: 'patient__scope-label' }, 'Scope'),
      h('span', { class: 'patient__scope-text' }, inScope.length > 0 ? describe(inScope) : 'No recording is analyzed and up to date yet.'),
      selected.size === 0 && inScope.length > 0 && tip(h('span', { class: 'tag', tabindex: 0 }, 'most recent'), DEFAULT_SCOPE),
      selected.size > 0 && tip(h('button', { class: 'button button--small', type: 'button', onclick: () => choose([...selected], false) }, 'Clear'),
        'Take every recording out of the selection. The tabs then show the test and hand recorded last.'));
  }

  /** Put recordings in scope or take them out, and show the new scope everywhere. */
  function choose(ids, on) {
    for (const id of ids) {
      if (on) selected.add(id);
      else selected.delete(id);
    }
    scopeChanged();
  }

  function scopeChanged() {
    renderScope();
    syncAddress();
    showScope();
    panels[tabset.selected()]?.refresh();
  }

  async function load() {
    try {
      const answer = (await api.patient(patient, signal)).recordings;
      rows = [...answer].sort((a, b) => (a.started_at ?? '￿').localeCompare(b.started_at ?? '￿'));
      // A recording that is no longer in the list cannot stay chosen. One that is still listed but can no longer be
      // compared stays chosen: the server then says why, in the tabs that need it.
      for (const id of [...selected]) if (!rows.some((row) => row.id === id)) selected.delete(id);
      comparisons.clear();
      const days = new Set(rows.map((row) => dayKey(row.started_at))).size;
      head.textContent = plural(rows.length, 'recording') + (days > 1 ? ` · ${plural(days, 'visit day')}` : '');
      if (!tabset) build();
      else {
        renderScope();
        redraw();
        panels[tabset.selected()]?.refresh();
      }
    } catch (error) {
      if (signal.aborted) return;
      replace(body, notice('This patient could not be loaded', error.message,
        h('a', { class: 'button', href: link.patients() }, 'Back to the patient list')));
    }
  }

  /** Ask the server to analyze something, then show the new state of the queue. */
  async function queue(request) {
    problem.hidden = true;
    try {
      await request();
    } catch (error) {
      if (signal.aborted) return;
      problem.textContent = `The analysis could not be started. ${error.message}`;
      problem.hidden = false;
    }
    refreshJobs();
    load();
  }

  // ---- Recordings ---------------------------------------------------------------

  /** The Score cell of each recording, so the progress of an analysis can be updated in place. */
  const scoreCells = new Map();
  /** The queue state of each recording when its cell was last drawn. */
  const queuePlaces = new Map();
  /** The checkbox of each recording, so that the selection can be shown in place. */
  const checkboxes = new Map();
  /** The box that selects every recording shown, and the recordings shown, as last drawn. */
  let selectAll = null;
  let shownRows = [];
  const actions = h('div', { class: 'toolbar' });

  /** The score of a recording that is ready; otherwise the state of its analysis and what can be done. */
  function scoreCell(row) {
    const cell = scoreCells.get(row.id) ?? h('td', { class: 'recordings__score' });
    scoreCells.set(row.id, cell);
    const job = jobOf(patient, row.id);
    queuePlaces.set(row.id, JSON.stringify(job));
    const waiting = (text, action) => h('div', { class: 'recordings__state' }, text,
      h('button', { class: 'button button--small', type: 'button', onclick: () => queue(() => api.processRecording(patient, row.id)) }, action));

    if (job?.state === 'running') {
      replace(cell, stepProgress(job),
        job.progress > 0 && h('progress', { class: 'progress', max: 1, value: job.progress, 'aria-label': STEP_LABELS[job.step] }));
    } else if (job?.state === 'queued') {
      replace(cell, 'Waiting for its turn');
    } else if (row.state === 'running') {
      // The list says so, and the queue has not been asked since.
      replace(cell, 'Being analyzed');
    } else if (row.state === 'ready' && row.older_than_review) {
      // The server reads the test again from the step that read the older corrections.
      replace(cell, waiting('Computed before the latest corrections', 'Read the test again'));
    } else if (row.state === 'ready') {
      const score = scoreOf(row);
      replace(cell, valueNode(score),
        // The score's own status is not the whole story: a check that affects it has a worse status.
        row.quality && isWorse(row.quality, score.value === null ? 'unavailable' : score.status)
          && h('a', { class: 'checks-pointer', href: link.checks(patient, row.id) }, 'Checks: ', statusNode(row.quality)));
    } else if (row.state === 'failed') {
      const [step, failed] = Object.entries(row.steps).find(([, s]) => s.state === 'failed');
      // The server's sentence says what went wrong; the technical error is in the hover help.
      const said = h('div', { class: 'attention' }, oneLine(`${STEP_LABELS[step]} failed: ${failed.message}`));
      replace(cell, failed.technical ? tip(said, `Technical detail: ${failed.technical}`) : said, waiting(null, 'Try again'));
    } else if (row.state === 'outdated') {
      replace(cell, waiting('Out of date', 'Analyze again'));
    } else {
      replace(cell, waiting(hasResult(row) ? 'Analysis not complete' : 'Not analyzed yet', 'Analyze'));
    }
    return cell;
  }

  function recordingRow(row, repeated) {
    const test = testOf(row);
    const about = [
      repeated && `attempt ${row.attempt}`,
      // A test the analysis did not recognize is known from the name of its folder alone, and the row says so.
      hasResult(row) && !row.task && row.task_hint && 'from the folder name',
      // A completed test is the normal case; only another ending is mentioned in the list.
      row.state === 'ready' && row.trial_status && row.trial_status !== 'completed' && lowerFirst(trialEnding(row.trial_status)),
    ].filter(Boolean);
    const checkbox = h('input', {
      type: 'checkbox',
      'aria-label': `Put the recording of ${formatClock(row.started_at)} in scope`,
      onchange: (event) => choose([row.id], event.target.checked),
    });
    checkboxes.set(row.id, checkbox);
    return h('tr', { class: litRecordings.has(row.id) ? 'recordings__row--lit' : null },
      h('td', { class: 'recordings__select' }, checkbox),
      h('th', { scope: 'row' }, h('a', { href: link.recording(patient, row.id) }, formatClock(row.started_at))),
      h('td', null,
        h('div', null, test ? testName(test) : 'Test not recognized'),
        about.length > 0 && h('div', { class: 'muted' }, capitalize(about.join(' · '))),
        row.excluded && h('div', { class: 'tag' }, 'Left out of comparisons')),
      h('td', null, row.hand ? handLabel(row.hand) : ''),
      scoreCell(row),
      h('td', null, row.note && oneLine(row.note)));
  }

  /** Set the check boxes of the list to the current selection: a recording that cannot be compared can only be taken out. */
  function showSelection() {
    for (const row of shownRows) {
      const checkbox = checkboxes.get(row.id);
      checkbox.checked = selected.has(row.id);
      checkbox.disabled = !selectable(patient, row) && !selected.has(row.id);
    }
    // The box in the heading is checked while every recording shown that can be chosen is chosen.
    const choosable = shownRows.filter((row) => selectable(patient, row));
    selectAll.checked = choosable.length > 0 && choosable.every((row) => selected.has(row.id));
    selectAll.disabled = choosable.length === 0;
    renderActions();
  }

  function renderActions() {
    const waiting = rows.filter((row) => needsAnalysis(row) && !jobOf(patient, row.id)).length;
    // A press opens the tab; the href lets it open in a new window.
    const to = (tab, enough, text, says) => tip(h('a', { class: `button${tab === 'compare' ? ' button--primary' : ''}`,
      href: dashboard(patient, { tab, ids: [...selected] }), 'aria-disabled': enough ? null : 'true',
      onclick: (event) => {
        event.preventDefault();
        if (enough) tabset.select(tab);
      } }, text), says);
    replace(actions,
      waiting > 0 && h('button', { class: 'button', type: 'button', onclick: () => queue(() => api.processPatient(patient)) },
        `Analyze everything that is waiting (${waiting})`),
      h('span', { class: 'toolbar__space' }),
      to('compare', selected.size >= 2, 'Compare selected', 'Opens the Compare tab. Takes two or more checked recordings.'),
      to('report', selected.size >= 1, 'Write report', 'Opens the Report tab with the checked recordings.'));
  }

  function setFilter(patch) {
    Object.assign(filters, patch);
    syncAddress();
    redraw();
  }

  function recordingsTab(pane) {
    function draw() {
      scoreCells.clear();
      queuePlaces.clear();
      checkboxes.clear();
      const tests = [...new Set(rows.map(testOf).filter(Boolean))].sort(naturalCompare);
      const hands = [...new Set(rows.map((row) => row.hand).filter(Boolean))].sort();
      const shown = rows.filter((row) => (!filters.test || testOf(row) === filters.test) && (!filters.hand || row.hand === filters.hand));

      const days = new Map();
      for (const row of shown) {
        const key = dayKey(row.started_at);
        days.set(key, [...(days.get(key) ?? []), row]);
      }
      const order = display.get().order;
      // Recordings whose time is not known have an empty key and come last either way.
      const dayKeys = [...days.keys()].sort((a, b) => (!a || !b ? (a ? -1 : 1) : order === 'newest' ? b.localeCompare(a) : a.localeCompare(b)));

      // An attempt number only means something when the test was repeated that day.
      const attempts = new Map();
      for (const row of rows) {
        const key = `${dayKey(row.started_at)}\n${testOf(row)}\n${row.hand}`;
        attempts.set(key, Math.max(attempts.get(key) ?? 0, row.attempt));
      }
      const repeated = (row) => attempts.get(`${dayKey(row.started_at)}\n${testOf(row)}\n${row.hand}`) > 1;

      shownRows = shown;
      selectAll = h('input', {
        type: 'checkbox',
        'aria-label': 'Put every recording shown in scope',
        // Not one that has been queued since the list was drawn.
        onchange: (event) => choose(shown.filter((row) => selectable(patient, row)).map((row) => row.id), event.target.checked),
      });

      // Only useful choices are offered: a filter when there are two or more tests or hands (or
      // one is already set, so that it can be cleared), and the order of days when there are two or more days.
      const choices = [
        (tests.length > 1 || filters.test)
          && select('filter-test', 'Test', [['', 'All tests'], ...tests.map((t) => [t, testName(t)])], filters.test, (test) => setFilter({ test })),
        (hands.length > 1 || filters.hand)
          && select('filter-hand', 'Hand', [['', 'Both hands'], ...hands.map((side) => [side, handLabel(side)])], filters.hand, (hand) => setFilter({ hand })),
        new Set(rows.map((row) => dayKey(row.started_at))).size > 1
          && select('filter-order', 'Order', [['newest', 'Newest day first'], ['oldest', 'Oldest day first']], order, (value) => {
            display.set({ order: value });
            draw();
          }),
      ].filter(Boolean);

      const heading = (title, says) => tip(h('th', { scope: 'col' }, title), says);
      replace(pane,
        h('div', { class: 'toolbar patient__toolbar' }, choices, actions),
        rows.length === 0 && notice('No recordings were found for this patient',
          'The patient folder holds no recording the app can read. A recording is a folder with one sub-folder per camera.'),
        rows.length > 0 && shown.length === 0 && h('p', null, 'No recording matches the chosen test and hand.'),
        shown.length > 0 && h('div', { class: 'table-scroll' }, h('table', { class: 'table recordings' },
          h('thead', null, h('tr', null,
            tip(h('th', { scope: 'col', class: 'recordings__select' }, selectAll), 'Checked recordings are the scope of every tab.'),
            heading('Time', 'When the recording was made. Opens the recording.'),
            heading('Test'), heading('Hand'),
            heading('Score', 'The test’s score with how far it can be trusted, or where the analysis stands. '
              + 'Select a value that is not simply measured to read why.'),
            heading('Note', 'The clinician’s note for the recording.'))),
          dayKeys.map((key) => h('tbody', null,
            h('tr', { class: 'recordings__day' }, h('th', { colspan: 6, scope: 'rowgroup' },
              key ? formatLongDate(days.get(key)[0].started_at) : 'Date not known')),
            days.get(key).map((row) => recordingRow(row, repeated(row))))))));
      showSelection();
    }
    redraw = draw;
    showScope = showSelection;
    draw();
    return () => {
      redraw = showScope = () => {};
      scoreCells.clear();
    };
  }

  // ---- Overview -----------------------------------------------------------------

  function overviewTab(pane) {
    let grid = null;
    function draw() {
      grid = rows.length > 0 ? overviewGrid({ patient, rows, selected, lit: litRecordings, onSelect: choose }) : null;
      replace(pane, grid ? grid.element : notice('No recordings were found for this patient', 'There is nothing to show yet.'));
    }
    redraw = draw;
    showScope = () => grid?.update();
    draw();
    return () => { redraw = showScope = () => {}; };
  }

  // ---- Trends and Compare -------------------------------------------------------

  const toRecordings = () => h('button', { class: 'button', type: 'button', onclick: () => tabset.select('recordings') }, 'Back to the recordings');

  /** A tab that shows the server's comparison of the scope: redrawn whenever the scope or the results change. */
  function comparisonTab(pane, title, show) {
    let shown = null;
    let asked = 0;
    async function draw() {
      const mine = ++asked;
      if (scopeIds().length === 0) {
        shown?.destroy?.();
        shown = null;
        replace(pane, notice('No recording is in scope', 'Recordings appear here once they are analyzed and up to date.', toRecordings()));
        return;
      }
      if (!shown) replace(pane, loading('Comparing the recordings…'));
      try {
        const answer = await comparison();
        if (mine !== asked) return;
        shown?.destroy?.();
        shown = show(answer);
        replace(pane, shown.element);
      } catch (error) {
        if (signal.aborted || mine !== asked) return;
        shown?.destroy?.();
        shown = null;
        // The server's message names the recording that blocks the comparison and says what to do about it.
        replace(pane, notice(title, error.message, toRecordings()));
      }
    }
    redraw = showScope = draw;
    draw();
    return () => {
      asked += 1;
      redraw = showScope = () => {};
      shown?.destroy?.();
    };
  }

  // ---- Report and Chat ----------------------------------------------------------

  /**
   * A sentence pointed at a moment or a measure: a moment opens the recording there, with the sentence's measure
   * highlighted; a measure alone is shown in Compare; a recording alone is opened.
   */
  function onRef(ref) {
    if (typeof ref.t === 'number' && ref.recording) {
      location.hash = link.recording(patient, ref.recording, { t: ref.t, measure: ref.measure });
    } else if (ref.measure) {
      lit = rowKeys(ref.measures ?? [ref.measure]);
      tabset.select('compare');
    } else if (ref.recording) {
      location.hash = link.recording(patient, ref.recording);
    }
  }

  /**
   * An answer named recordings and measures: they are marked in the list, the overview, Trends and Compare. The scope
   * stays as the clinician set it, so that the next question is still about the same recordings.
   */
  function onFocus(focus) {
    lit = rowKeys(focus.measures);
    litRecordings = new Set(focus.recordings);
  }

  function build() {
    const asked = TABS.includes(route.query.tab) ? route.query.tab : undefined;
    tabset = tabs({
      id: 'patient',
      label: 'Views of this patient',
      selected: asked,
      onSelect: (key) => {
        syncAddress();
        panels[key]?.refresh();
      },
      items: [
        { key: 'recordings', label: 'Recordings', tip: 'Every recording by day. Check recordings to put them in scope.', render: recordingsTab },
        { key: 'overview', label: 'Overview', tip: 'Scores by test, hand and visit day. Click a score to put it in scope; double-click to open the recording.',
          render: overviewTab },
        { key: 'trends', label: 'Trends', tip: 'The score and chosen measures over the recordings in scope, with the change since the first and the previous one.',
          render: (pane) => comparisonTab(pane, 'The trends could not be shown', ({ groups, notes }) => trendsTab({ patient, groups, notes, lit })) },
        { key: 'compare', label: 'Compare', tip: 'The recordings in scope side by side, measure by measure.',
          render: (pane) => comparisonTab(pane, 'The recordings could not be compared',
            ({ groups, notes }) => ({ element: compareTab({ patient, groups, notes, lit }) })) },
        { key: 'report', label: 'Report', keep: true, tip: 'A note about the recordings in scope, to edit, copy, download or print.',
          render: (pane) => {
            panels.report = createReportPanel({ patient, recordings: scopeIds, onRef, signal, showScope: false, printsPage: true, wayBack: [toRecordings()] });
            // The old note address redirects here; this panel is the note.
            replace(pane, h('div', { class: 'note patient__report' }, panels.report.element));
          } },
        { key: 'chat', label: 'Chat', keep: true, tip: 'Questions about the recordings in scope, answered from their results.',
          render: (pane) => {
            panels.chat = createChatPanel({ patient, recordings: scopeIds, onRef, onFocus, signal, showScope: false });
            replace(pane, h('div', { class: 'patient__chat' }, panels.chat.element));
          } },
      ],
    });
    renderScope();
    replace(body, scopeLine, tabset.element);
    syncAddress();
  }

  const stopListening = onJobs((jobs, finished) => {
    if (!rows) return;
    if (finished.some((job) => job.patient === patient)) {
      load();
      return;
    }
    // Only cells whose place in the queue changed are redrawn, so that a
    // button elsewhere in the list keeps the keyboard focus while progress ticks.
    for (const row of rows) {
      if (scoreCells.has(row.id) && queuePlaces.get(row.id) !== JSON.stringify(jobOf(patient, row.id))) scoreCell(row);
    }
    // A recording queued since the list was drawn can no longer be chosen and does not
    // stay chosen, even when the filters hide its row.
    const taken = [...selected].filter((id) => jobOf(patient, id));
    if (taken.length > 0) choose(taken, false);
    else if (tabset?.selected() === 'recordings') showScope();
  });
  load();
  refreshJobs();
  return () => {
    stopListening();
    tabset?.destroy();
  };
}
