/**
 * Addresses of the app's views.
 *
 * Every view lives behind a hash address, so it can be bookmarked and the browser's
 * back button works:
 *
 *   #/                                        patients
 *   #/patient/<id>                            one patient's recordings (?test=&hand=)
 *   #/patient/<id>/recording/<recording>      one recording (?show=checks opens it at its checks; ?tab= at one of
 *                                             its tabs; ?t= at a moment, in seconds; ?measure= at a measure)
 *   #/patient/<id>/compare?ids=a,b            earlier address; leads to the patient's Compare tab
 *   #/patient/<id>/note?ids=a,b               earlier address; leads to the patient's Report tab
 *   #/settings
 *   #/setup                                   what is needed before the first analysis
 */

const enc = encodeURIComponent;

function decode(text) {
  try {
    return decodeURIComponent(text);
  } catch {
    // A hand-edited address with a stray "%": use it as typed.
    return text;
  }
}

function withQuery(address, parameters) {
  const pairs = Object.entries(parameters).filter(([, value]) => value || value === 0);
  return pairs.length ? `${address}?${pairs.map(([key, value]) => `${key}=${enc(value)}`).join('&')}` : address;
}

export const link = {
  patients: () => '#/',
  /** @param {string} patient @param {{test?: string, hand?: string}} [filters] */
  patient: (patient, filters = {}) => withQuery(`#/patient/${enc(patient)}`, filters),
  /**
   * @param {string} patient @param {string} recording
   * @param {{tab?: string, t?: number, measure?: string, show?: string}} [at]  Where to open it: a tab, a moment, a measure.
   */
  recording: (patient, recording, at = {}) => withQuery(`#/patient/${enc(patient)}/recording/${enc(recording)}`, at),
  /** A recording, opened at the checks on how far it can be trusted. */
  checks: (patient, recording) => link.recording(patient, recording, { show: 'checks' }),
  settings: () => '#/settings',
  setup: () => '#/setup',
};

/**
 * @typedef {object} Route
 * @property {'patients'|'patient'|'recording'|'compare'|'note'|'settings'|'setup'|'unknown'} view
 * @property {string} [patient]
 * @property {string} [recording]
 * @property {string[]} [ids]              Recordings chosen (compare, note, and a patient's page opened with a selection).
 * @property {Object<string, string>} query
 */

/**
 * @param {string} hash  `location.hash`
 * @returns {Route}
 */
export function parseRoute(hash) {
  const [address, queryText = ''] = hash.replace(/^#/, '').split('?');
  const parts = address.split('/').filter(Boolean).map(decode);

  // Values are split before decoding so that an encoded comma inside an id survives.
  const raw = Object.fromEntries(queryText.split('&').filter(Boolean).map((pair) => {
    const [key, value = ''] = pair.split('=');
    return [decode(key), value];
  }));
  const query = Object.fromEntries(Object.entries(raw).map(([key, value]) => [key, decode(value)]));
  const ids = (raw.ids ?? '').split(',').filter(Boolean).map(decode);

  if (parts.length === 0) return { view: 'patients', query };
  if (parts[0] === 'settings' && parts.length === 1) return { view: 'settings', query };
  if (parts[0] === 'setup' && parts.length === 1) return { view: 'setup', query };
  if (parts[0] === 'patient' && parts.length >= 2) {
    const patient = parts[1];
    if (parts.length === 2) return { view: 'patient', patient, ids, query };
    if (parts[2] === 'recording' && parts.length === 4) return { view: 'recording', patient, recording: parts[3], query };
    if (parts[2] === 'compare' && parts.length === 3) return { view: 'compare', patient, ids, query };
    if (parts[2] === 'note' && parts.length === 3) return { view: 'note', patient, ids, query };
  }
  return { view: 'unknown', query };
}
