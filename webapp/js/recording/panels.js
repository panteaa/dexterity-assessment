/**
 * How far a recording can be trusted: the checks, and the requests they make.
 *
 * A check that asks the clinician to do something (choose the hand, confirm the
 * test, look again at the video) is shown as a slim banner at the top of the page,
 * whether or not it affects the score; the panel lists the others. The printed sheet
 * (sheet.js) lists them all.
 */

import { h, replace } from '../dom.js';
import { tip } from '../tip.js';
import { isWorse, statusNode, worstOf } from '../trust.js';

/** @typedef {import('./model.js').RecordingModel} RecordingModel */

/** Checks with the same label are grouped: each label appears once, in the order of its first check, with its checks. */
export function byLabel(items) {
  const groups = new Map();
  for (const item of items) groups.set(item.label, [...(groups.get(item.label) ?? []), item]);
  return [...groups];
}

/**
 * The checks of a result in the order they are read: those that affect the score
 * first, then the others.
 * @param {RecordingModel} model
 */
export function checksOf(model) {
  const items = model.result.quality?.items ?? [];
  return { counted: items.filter((item) => item.affects_score), others: items.filter((item) => !item.affects_score) };
}

/** What each check under one label found: one sentence, or a list of them. */
export function checkTexts(shown) {
  return shown.length === 1 ? h('div', null, shown[0].text) : h('ul', null, shown.map((item) => h('li', null, item.text)));
}

/**
 * @returns {{quality: HTMLElement, asks: HTMLElement, update: (model: RecordingModel) => void}}
 *   `quality` is the panel, `asks` the banners for the top of the page.
 */
export function createPanels() {
  const checks = h('div');
  const quality = h('section', { class: 'quality', id: 'quality', tabindex: -1 },
    h('h2', null, tip(h('span', { class: 'term', tabindex: 0 }, 'How far to trust this recording'),
      'What the software checked about the recording. Overall is the worst of the score\'s own status and of the checks that bear on the score.')),
    checks);
  const asks = h('div', { class: 'asks no-print' });

  return {
    quality,
    asks,
    /** @param {RecordingModel} model */
    update(model) {
      const report = model.result.quality;
      // Overall is the worst of the score's own status and of the checks that affect
      // the score. Those checks come first; the rest follow under their own heading,
      // more quietly, so that it is clear which checks lowered Overall.
      const { counted, others } = checksOf(model);
      // One label with its checks, shown with the worst of their statuses. Checks that ask for something are at the top of the page.
      const entry = ([name, group]) => {
        const shown = group.filter((item) => !item.asks);
        return shown.length > 0 && h('li', null,
          h('div', { class: 'checks__head' }, h('strong', null, name), statusNode(worstOf(group.map((item) => item.status)))),
          checkTexts(shown));
      };
      const list = (shown, quiet) => h('ul', { class: quiet ? 'checks checks--quiet' : 'checks' }, byLabel(shown).map(entry));
      // The checks that are as bad as Overall and therefore set it. If there are none, the score's own status set it; if
      // all of them are requests, they appear at the top of the page only.
      const setting = report ? counted.filter((item) => !isWorse(report.overall, item.status)) : [];
      replace(checks, report && [
        h('p', { class: 'quality__overall' }, 'Overall: ', statusNode(report.overall)),
        model.result.task?.outcome && setting.length === 0
          && h('p', { class: 'muted' }, 'Set by the status of the score itself; select the score to read its reasons.'),
        setting.length > 0 && setting.every((item) => item.asks)
          && h('p', { class: 'muted' }, 'Set by what the top of the page asks you to check.'),
        list(counted, false),
        others.some((item) => !item.asks) && [h('h3', { class: 'checks__aside' }, 'Not counted in Overall'), list(others, true)],
      ]);
      // In the panel's order, those that affect the score first; the requests under one label share a banner.
      replace(asks, byLabel([...counted, ...others].filter((item) => item.asks)).map(([name, group]) => (group.length === 1
        ? h('p', { class: 'banner banner--slim' }, h('strong', null, `${name}: `), group[0].text)
        : h('div', { class: 'banner banner--slim' }, h('strong', null, name), h('ul', { class: 'banner__list' }, group.map((item) => h('li', null, item.text)))))));
    },
  };
}
