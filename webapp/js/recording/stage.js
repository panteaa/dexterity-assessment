/**
 * The pictures of the recording view: the camera videos and the 3D view. The 3D view
 * is one of three things: a small picture that the page places (under the score
 * card), one more picture beside the videos where the window has room, or the large
 * picture with the videos small beside it.
 *
 * Each video is drawn through a canvas, so that what is drawn on top of it (the
 * tracked hand, other hands, the test equipment) is zoomed and moved together with
 * the picture. The points drawn on a picture are those stored for exactly that
 * picture; they are looked up by the number of the picture on screen, not by the
 * clock.
 */

import { WHEEL_ZOOM_HINT, cssColor, fitCanvas, fixedCanvas, onResize, wheelZoom } from '../canvas.js';
import { h, replace } from '../dom.js';
import { lowerFirst } from '../format.js';
import { FINGERS, POINT_STYLES, WRIST, drawHand, drawPoint } from '../hand.js';
import { display } from '../store.js';
import { pixelAt, sampleAt, styleAt } from './model.js';
import { tip } from '../tip.js';
import { createScene3d } from './scene3d.js';

/** @typedef {import('./model.js').RecordingModel} RecordingModel */

const MAX_ZOOM = 8;
/** Radius of the sample points in the key under the pictures. */
const LEGEND_PX = 4;
/**
 * Radius of a hand point on screen, in CSS pixels, with the whole picture in view.
 * Small, because at that size a hand is only a few dozen pixels across and the
 * points must not hide it; zooming in lets them grow, up to twice this.
 */
const POINT_PX = 2;
/** Space between two pictures, in pixels. */
const GAP_PX = 8;
/** The largest share of the stage's width the videos take while the 3D view is the large picture. */
const BESIDE_3D = 0.4;
/** The minimum width, in pixels, at which the 3D view goes beside the videos as a picture of their height. */
const BESIDE_MIN_PX = 200;

/**
 * The window size at which the recording page is one screen that does not scroll;
 * the videos are then sized to the space the page gives them (`fit`).
 */
export const ONE_SCREEN = '(min-width: 1100px) and (min-height: 620px)';

/**
 * One camera's video with its overlays.
 * @param {() => RecordingModel} getModel  The model may be replaced after a new analysis.
 * @param {number} index                   Which of the model's cameras this is.
 */
function createCameraPane(getModel, index) {
  const camera = () => getModel().cameras[index];
  const first = camera();
  const canvas = h('canvas', { class: 'pane__canvas', role: 'img', 'aria-label': `${first.label}: the video with the tracked hand drawn on it` });
  const message = h('p', { class: 'pane__message', hidden: true });
  // Kept in the page but out of sight: some browsers do not decode a video that is not displayed.
  const video = first.videoUrl ? h('video', { class: 'pane__video', src: first.videoUrl, muted: true, playsInline: true, preload: 'auto' }) : null;

  /** Picture on screen: its number in the video, or -1 when the camera has none for this moment. */
  let frame = -1;
  let failed = false;
  /** Whether a picture is on the canvas now. */
  let painted = false;
  // The part of the picture in view: magnification, and the picture point at the center as fractions.
  const view = { zoom: 1, x: 0.5, y: 0.5 };

  function keepInside() {
    const half = 0.5 / view.zoom;
    view.x = Math.min(1 - half, Math.max(half, view.x));
    view.y = Math.min(1 - half, Math.max(half, view.y));
  }

  /** Zoom while keeping the picture point under (px, py) where it is. */
  function zoomAt(factor, px, py) {
    const { clientWidth: width, clientHeight: height } = canvas;
    const before = view.zoom;
    view.zoom = Math.min(MAX_ZOOM, Math.max(1, view.zoom * factor));
    view.x += ((px - width / 2) / width) * (1 / before - 1 / view.zoom);
    view.y += ((py - height / 2) / height) * (1 / before - 1 / view.zoom);
    keepInside();
    draw();
  }

  function drawApparatus(ctx, unit) {
    const parts = getModel().result.task?.apparatus?.display?.pixels?.[camera().serial];
    if (!parts) return;
    const seen = (point) => point[0] !== null;
    ctx.save();
    ctx.lineJoin = 'round';
    for (const [stroke, width] of [[cssColor('--hand-outline'), 2 * unit], [cssColor('--equipment'), 1 * unit]]) {
      ctx.strokeStyle = stroke;
      ctx.lineWidth = width;
      for (const [name, points] of Object.entries(parts)) {
        if (name === 'sites') {
          for (const point of points.filter(seen)) {
            ctx.beginPath();
            ctx.arc(point[0], point[1], 3.5 * unit, 0, 2 * Math.PI);
            ctx.stroke();
          }
        } else if (points.every(seen)) {
          // An outline with a corner behind the camera cannot be drawn truthfully, so it is left out.
          ctx.beginPath();
          points.forEach((point, i) => (i === 0 ? ctx.moveTo(point[0], point[1]) : ctx.lineTo(point[0], point[1])));
          ctx.closePath();
          ctx.stroke();
        }
      }
    }
    ctx.restore();
  }

  function drawHands(ctx, unit, show) {
    const model = getModel();
    if (!camera().overlay || !model.skeleton) return;
    const sample = sampleAt(model.skeleton, camera().times[frame]);
    if (sample < 0) return;
    for (let hand = 0; hand < model.hands; hand++) {
      const tested = hand === model.tested;
      if (tested ? !show.overlayHand : !show.overlayOtherHands) continue;
      drawHand(ctx,
        (point) => pixelAt(model, camera(), frame, hand, point),
        (point) => styleAt(model, sample, hand, point),
        { size: POINT_PX * Math.min(2, Math.sqrt(view.zoom)) * unit, muted: !tested });
      const wrist = !tested && pixelAt(model, camera(), frame, hand, WRIST);
      if (wrist) {
        ctx.font = `${12 * unit}px system-ui, sans-serif`;
        ctx.lineWidth = 3 * unit;
        ctx.strokeStyle = cssColor('--hand-outline');
        ctx.fillStyle = cssColor('--hand-other');
        ctx.strokeText('other hand', wrist[0] + 8 * unit, wrist[1]);
        ctx.fillText('other hand', wrist[0] + 8 * unit, wrist[1]);
      }
    }
  }

  function draw() {
    const fetching = video && !failed && frame >= 0 && video.readyState < HTMLMediaElement.HAVE_CURRENT_DATA;
    // While the video fetches its next picture, the one on screen stays, with its own points.
    if (fetching && painted) return;
    const { ctx, width, height } = fitCanvas(canvas);
    ctx.clearRect(0, 0, width, height);
    const problem = !video ? 'No video was made for this camera.'
      : failed ? 'The video of this camera could not be loaded.'
        : frame < 0 ? 'This camera has no picture at this moment.'
          : fetching ? 'Loading the video…' : '';
    message.textContent = problem;
    message.hidden = problem === '';
    painted = problem === '';
    // The "Whole picture" button is offered only while the picture is zoomed in.
    whole.hidden = view.zoom === 1;
    if (problem) return;

    const { width: pictureWidth, height: pictureHeight } = camera();
    const scale = (width / pictureWidth) * view.zoom;
    ctx.save();
    ctx.translate(width / 2 - view.x * pictureWidth * scale, height / 2 - view.y * pictureHeight * scale);
    ctx.scale(scale, scale);
    ctx.drawImage(video, 0, 0, pictureWidth, pictureHeight);
    // Inside the scaled drawing, one CSS pixel is this many picture pixels.
    const unit = 1 / scale;
    const show = display.get();
    if (show.overlayApparatus) drawApparatus(ctx, unit);
    drawHands(ctx, unit, show);
    ctx.restore();
  }

  video?.addEventListener('error', () => {
    failed = true;
    draw();
  });

  let drag = null;
  canvas.addEventListener('pointerdown', (event) => {
    drag = { x: event.clientX, y: event.clientY };
    canvas.setPointerCapture(event.pointerId);
  });
  canvas.addEventListener('pointermove', (event) => {
    if (!drag) return;
    view.x -= (event.clientX - drag.x) / (canvas.clientWidth * view.zoom);
    view.y -= (event.clientY - drag.y) / (canvas.clientHeight * view.zoom);
    drag = { x: event.clientX, y: event.clientY };
    keepInside();
    draw();
  });
  const release = () => { drag = null; };
  canvas.addEventListener('pointerup', release);
  canvas.addEventListener('pointercancel', release);
  canvas.addEventListener('wheel', (event) => {
    const factor = wheelZoom(event);
    if (factor !== null) zoomAt(factor, event.offsetX, event.offsetY);
  }, { passive: false });
  const center = () => [canvas.clientWidth / 2, canvas.clientHeight / 2];
  const reset = () => {
    Object.assign(view, { zoom: 1, x: 0.5, y: 0.5 });
    draw();
  };
  canvas.addEventListener('dblclick', reset);

  const button = (label, name, onclick) => h('button', { class: 'pane__button', type: 'button', 'aria-label': `${name}: ${first.label}`, onclick }, label);
  const whole = button('Whole picture', 'Show the whole picture', reset);
  whole.hidden = true;
  const element = h('div', { class: 'pane pane--camera', style: `aspect-ratio: ${first.width} / ${first.height}` },
    video, canvas, message,
    h('span', { class: 'pane__label' }, first.label),
    h('div', { class: 'pane__tools' },
      button('+', 'Zoom in', () => zoomAt(1.5, ...center())),
      button('−', 'Zoom out', () => zoomAt(1 / 1.5, ...center())),
      whole),
    h('span', { class: 'pane__hint' }, `Drag to move · ${WHEEL_ZOOM_HINT}`));
  const stopWatching = onResize(canvas, draw);

  return {
    element,
    video,
    /** @param {number} shown Number of the picture the video shows, -1 for none. */
    showPicture(shown) {
      // While playing outside this camera's span, "no picture" is reported on every tick.
      if (shown < 0 && frame < 0) return;
      frame = shown;
      draw();
    },
    draw,
    destroy() {
      stopWatching();
      // Without this the browser would go on fetching the video after the view is left.
      video?.removeAttribute('src');
      video?.load();
    },
  };
}

/** The key to the hand drawn on the pictures: what the shapes and colors of its points mean. */
function overlayLegend(uncertainMm) {
  const sample = (paint) => {
    const { canvas, ctx } = fixedCanvas(18, 18);
    canvas.className = 'legend__dark';
    paint(ctx);
    return canvas;
  };
  const entry = (picture, text) => h('span', { class: 'legend__entry' }, picture, text);
  return h('div', { class: 'legend' },
    h('span', { class: 'legend__title' }, 'Points of the hand'),
    POINT_STYLES.map(({ key, label }) => entry(
      sample((ctx) => drawPoint(ctx, 9, 9, key, cssColor('--hand-wrist'), LEGEND_PX)),
      key === 'uncertain' ? `${label} (may be more than ${uncertainMm} mm off)` : label)),
    entry(null, 'Not found: nothing drawn'),
    h('span', { class: 'legend__title' }, 'Colors'),
    FINGERS.map((finger) => entry(sample((ctx) => drawPoint(ctx, 9, 9, 'both', cssColor(finger.color), LEGEND_PX)), finger.name)),
    entry(sample((ctx) => drawPoint(ctx, 9, 9, 'both', cssColor('--hand-other'), LEGEND_PX)), 'Another hand'));
}

/**
 * @param {RecordingModel} initial
 * @returns {{element: HTMLElement, scene: HTMLElement, options: HTMLElement, legend: HTMLElement,
 *   tracks: import('./playback.js').Track[], fit: (maxHeight: number|null) => number,
 *   showPicture: (track: number, frame: number) => void, showTime: (t: number) => void,
 *   setModel: (model: RecordingModel) => void, destroy: () => void}}
 *   `tracks` lists the cameras that have a video, in the order `showPicture` numbers them. `scene` holds the 3D
 *   view while it is small and not beside the videos, `options` is the choice of what is drawn on the videos and `legend` is the key to the
 *   hand; the page places all three.
 */
export function createStage(initial) {
  let model = initial;
  const panes = model.cameras.map((camera, index) => createCameraPane(() => model, index));
  const withVideo = panes.filter((pane) => pane.video);
  const scene = createScene3d({ onSize: () => display.set({ sceneLarge: !display.get().sceneLarge }) });
  scene.setModel(model);

  const toggle = (key, label, help) => tip(h('label', { class: 'checkbox' },
    h('input', { type: 'checkbox', checked: display.get()[key], dataset: { key },
      onchange: (event) => display.set({ [key]: event.target.checked }) }), label), help);
  const options = h('div', { class: 'options' },
    h('div', { class: 'options__title' }, 'Draw on the videos'),
    toggle('overlayHand', 'Tested hand', 'The tracked points of the hand that did the test.'),
    toggle('overlayOtherHands', 'Other hands', 'Every other hand in view, in gray.'),
    toggle('overlayApparatus', 'Test equipment', 'The outline of the equipment as the software found it.'));
  const notes = h('div', { class: 'stage__notes' });
  const videos = h('div', { class: 'stage__videos', dataset: { cameras: panes.length } },
    panes.map((pane) => pane.element),
    panes.length === 0 && h('p', { class: 'pane pane--empty' }, 'This recording has no camera pictures.'));
  // The container of the 3D view while it is small, for the page to place. When it is large, or the videos leave
  // room beside them, the view is in the row of the videos instead.
  const small = h('div', { class: 'stage__small' }, scene.element);
  const row = h('div', { class: 'stage__row' }, videos);
  const element = h('div', { class: 'stage' }, row, notes);
  const legend = overlayLegend(model.result.uncertain_mm);

  /** Whether the 3D view is in the row of the videos, as a picture of their height; it is when the window has room. */
  let inRowWithVideos = false;

  /** Put the 3D view where it belongs now: large or as one more picture beside the videos, else small with the score. */
  function placeScene() {
    const home = large3d() || inRowWithVideos ? row : small;
    if (scene.element.parentNode !== home) home.append(scene.element);
    element.classList.toggle('stage--3d', large3d());
    element.classList.toggle('stage--3d-beside', !large3d() && inRowWithVideos);
    if (large3d() || !inRowWithVideos) scene.element.style.width = scene.element.style.height = '';
  }

  /** Whether the 3D view is the large picture, with the videos small beside it. */
  const large3d = () => display.get().sceneLarge && panes.length > 0;

  /**
   * Size the videos to the space the page has for them: as wide as the stage, and
   * together no taller than `maxHeight`. They keep their shape and are placed side
   * by side or stacked, whichever makes them larger. While the 3D view is the
   * large picture, the videos are stacked in at most a fixed share of the width
   * (`BESIDE_3D`), and the 3D view gets the rest. With null, the stylesheet
   * lays everything out by its width alone, as in a window that scrolls.
   * @param {number|null} maxHeight  Pixels the stage may take, including the notes under the videos.
   * @returns {number} The height the stage then takes, in pixels.
   */
  function fit(maxHeight) {
    const width = element.clientWidth;
    if (maxHeight === null || panes.length === 0 || width === 0) {
      element.removeAttribute('data-arrange');
      videos.style.width = '';
      inRowWithVideos = false;
      placeScene();
      return element.offsetHeight;
    }
    const said = notes.offsetHeight > 0 ? notes.offsetHeight + GAP_PX : 0;
    const height = Math.max(60, maxHeight - said);
    const count = panes.length;
    const shape = model.cameras[0].width / model.cameras[0].height;
    const between = GAP_PX * (count - 1);
    // The width of one video with the videos in a row, and with them in a column.
    const inRow = Math.min((width - between) / count, height * shape);
    const inColumn = Math.min(((height - between) / count) * shape, width * (large3d() ? BESIDE_3D : 1));
    const inARow = !large3d() && (count === 1 || inRow >= inColumn);
    const one = Math.max(80, Math.floor(inARow ? inRow : inColumn));
    element.dataset.arrange = inARow ? 'row' : 'column';
    videos.style.width = `${inARow ? one * count + between : one}px`;
    // Width the videos leave free (a short band on a wide window) goes to the 3D
    // view, which then becomes one more picture beside them instead of the small one.
    const spare = width - (one * count + between) - GAP_PX;
    inRowWithVideos = !large3d() && inARow && spare >= BESIDE_MIN_PX;
    placeScene();
    if (inRowWithVideos) {
      scene.element.style.width = `${Math.floor(Math.min(spare, one))}px`;
      scene.element.style.height = `${Math.floor(one / shape)}px`;
    }
    // The large 3D view gets all the available height.
    return Math.ceil((large3d() ? height : inARow ? one / shape : (one / shape) * count + between) + said);
  }

  /** Follow the display preferences: the size of the 3D view, and what is drawn on the videos. */
  function applyDisplay() {
    const { sceneLarge } = display.get();
    scene.setLarge(sceneLarge);
    placeScene();
    for (const input of options.querySelectorAll('input')) input.checked = display.get()[input.dataset.key];
    for (const pane of panes) pane.draw();
  }

  /** Show a plain message when something that is switched on cannot be drawn. */
  function renderNotes() {
    const missing = model.cameras.filter((camera) => camera.videoUrl && !camera.overlay).map((camera) => lowerFirst(camera.label));
    const one = missing.length === 1;
    replace(notes,
      model.hands > 0 && missing.length > 0 && h('p', { class: 'banner' },
        `The hand cannot be drawn on the ${one ? 'picture' : 'pictures'} of ${missing.join(' and ')}: its position in `
          + `${one ? 'that picture' : 'them'} is not known.`),
      model.hands === 0 && h('p', { class: 'banner' }, 'No hand was found in this recording, so there is no hand to draw.'));
  }

  const stopListening = display.subscribe(applyDisplay);
  applyDisplay();
  renderNotes();

  return {
    element,
    scene: small,
    options,
    legend,
    tracks: withVideo.map((pane) => {
      const camera = model.cameras[panes.indexOf(pane)];
      return { video: pane.video, times: camera.times, fps: camera.fps };
    }),
    showPicture: (track, frame) => withVideo[track].showPicture(frame),
    fit,
    showTime: (t) => scene.showTime(t),
    setModel(next) {
      model = next;
      scene.setModel(model);
      renderNotes();
      for (const pane of panes) pane.draw();
    },
    destroy() {
      stopListening();
      scene.destroy();
      for (const pane of panes) pane.destroy();
    },
  };
}
