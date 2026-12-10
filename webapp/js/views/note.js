/**
 * The old note address, #/patient/<id>/note?ids=a,b. The note is the Report tab
 * of the patient page, so the address redirects there with the same recordings
 * in scope.
 */

import { dashboard } from '../patient/address.js';

/**
 * @param {HTMLElement} container
 * @param {import('../router.js').Route} route
 */
export function mount(container, route) {
  location.replace(dashboard(route.patient, { tab: 'report', ids: route.ids }));
}
