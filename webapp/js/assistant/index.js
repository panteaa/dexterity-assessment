/**
 * The assistant: a report about recordings, and a chat about them. Both panels
 * work for any set of recordings of one patient, so the patient page and the
 * recording page use the same two.
 *
 *   createReportPanel({patient, recordings: () => [ids], onRef, signal})          -> {element, refresh()}
 *   createChatPanel({patient, recordings: () => [ids], onRef, onFocus, signal})   -> {element, refresh()}
 *
 * `recordings` is called each time for the current scope; call `refresh()` when
 * it may have changed. `signal` is the view's: once aborted, late answers are
 * dropped. Styles are in css/assistant.css.
 *
 * `onRef(ref)` is called when a sentence, or a small button after it, is selected:
 *   ref.recording   always: the recording the sentence is about
 *   ref.t           seconds into that recording, when the sentence names a moment
 *   ref.measure     the key of the measure the sentence is about, when it names one:
 *                   a measure of result.measures, "score", "count.<key>", or a joint
 *                   of result.rom
 *   ref.measures    with `measure`: every measure the sentence names, `measure` first
 * A report sentence about one recording passes its moment and its measure in one
 * call; the page decides what to show for each.
 * `onFocus({recordings, measures})` is called when a chat answer names what the
 * page should show.
 *
 * Further options: createReportPanel({..., showScope = true, printsPage = false,
 * wayBack = []}) and createChatPanel({..., showScope = true}); see each module.
 */

export { createChatPanel } from './chat.js';
export { createReportPanel } from './report.js';
