/**
 * The address of the patient page, including what it shows: the tab, the
 * recordings in scope and the filters of the list. A view can then be bookmarked,
 * and the old compare and note addresses can redirect to it.
 *
 *   #/patient/<id>?tab=compare&ids=a,b&test=9HPT&hand=right
 */

const enc = encodeURIComponent;

/**
 * @param {string} patient
 * @param {{tab?: string, ids?: string[], test?: string, hand?: string}} [shown]
 */
export function dashboard(patient, { tab, ids = [], test, hand } = {}) {
  const pairs = [
    tab && `tab=${enc(tab)}`,
    // Each id is encoded by itself, so that a comma inside one is not read as the end of it.
    ids.length > 0 && `ids=${ids.map(enc).join(',')}`,
    test && `test=${enc(test)}`,
    hand && `hand=${enc(hand)}`,
  ].filter(Boolean);
  return `#/patient/${enc(patient)}${pairs.length > 0 ? `?${pairs.join('&')}` : ''}`;
}

/** The recordings an address names, in its order. */
export function idsIn(hash) {
  const raw = /[?&]ids=([^&]*)/.exec(hash)?.[1] ?? '';
  return raw.split(',').filter(Boolean).map((id) => {
    try {
      return decodeURIComponent(id);
    } catch {
      return id;
    }
  });
}
