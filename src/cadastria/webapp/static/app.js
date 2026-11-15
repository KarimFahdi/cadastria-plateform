'use strict';

/* CadastrIA — page unique : dépôt, suivi, vérification, carte. */

const app = document.getElementById('app');
const SVG_NS = 'http://www.w3.org/2000/svg';

const state = {
  status: null,      // réponse de /api/status
  job: null,         // plan en cours
  values: {},        // id de graduation -> nombre ou null
  points: [],        // points manuels : {x, y, X, Y} (x, y en pixels pleine résolution)
  mode: 'ticks',     // 'ticks' (graduations) ou 'points' (points manuels)
  epsg: 26191,
  solution: null,    // dernier calcul de calage
  autoTried: false,  // le calage automatique a déjà été lancé pour ce plan
  autoDone: false,   // le résultat affiché vient du calage automatique
  saved: null,       // saisie qui a donné le résultat affiché, pour « Annuler les corrections »
  look: 'full',      // affichage du plan sur la carte : 'full' (feuille entière) ou 'lines' (traits seuls)
  opacity: 70,       // opacité du plan sur la carte, en pourcentage
  base: 'google',    // fond de carte : 'google' (satellite hybride), 'plan' ou 'satellite' (Esri)
  loaded: false,     // les valeurs ont été initialisées depuis l'analyse
  hot: null,         // graduation survolée
  phase: 'analysis', // ce que montre l'écran de progression
  startedAt: 0,
  poll: null,
  checkTimer: null,
  viewer: null,
  map: null,
};

/* Fonds de carte du résultat. Le premier est celui par défaut.
   L'adresse Google est celle utilisée dans QGIS (« Google Satellite Hybrid ») ;
   lyrs=y = photo satellite + routes et noms, hl=fr = noms en français.
   « short » est le nom écrit sous la vignette du sélecteur posé sur la carte. */
const BASE_LAYERS = {
  google: {
    label: 'Google satellite hybride (photo, routes et noms)',
    short: 'Satellite',
    url: 'https://mt{s}.google.com/vt/lyrs=y&hl=fr&x={x}&y={y}&z={z}',
    options: { subdomains: '0123', maxZoom: 22, maxNativeZoom: 20, attribution: 'Imagerie © Google' },
  },
  plan: {
    label: 'Plan OpenStreetMap',
    short: 'Plan',
    url: 'https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png',
    options: { maxZoom: 22, maxNativeZoom: 19, attribution: '© OpenStreetMap' },
  },
  satellite: {
    label: 'Satellite Esri (photo seule)',
    short: 'Esri',
    url: 'https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}',
    options: { maxZoom: 22, maxNativeZoom: 18, attribution: 'Imagerie © Esri' },
  },
};

const AUTHORS = [
  ['Karim Fahdi', 'https://www.linkedin.com/in/karim-fahdi-36a38b380'],
  ['Hamza Zouine', 'https://www.linkedin.com/in/hamza-zouine-383336167'],
];

const LINKEDIN_ICON = '<svg viewBox="0 0 24 24" width="16" height="16" aria-hidden="true"><path fill="#0a66c2" d="M20.45 20.45h-3.56v-5.57c0-1.33-.02-3.04-1.85-3.04-1.85 0-2.13 1.45-2.13 2.94v5.67H9.35V9h3.41v1.56h.05c.48-.9 1.64-1.85 3.37-1.85 3.6 0 4.27 2.37 4.27 5.46v6.28zM5.34 7.43a2.06 2.06 0 1 1 0-4.12 2.06 2.06 0 0 1 0 4.12zM7.12 20.45H3.56V9h3.56v11.45zM22.22 0H1.77C.79 0 0 .77 0 1.73v20.54C0 23.23.79 24 1.77 24h20.45c.98 0 1.78-.77 1.78-1.73V1.73C24 .77 23.2 0 22.22 0z"/></svg>';

const LAYERS_ICON = '<svg viewBox="0 0 24 24" width="14" height="14" fill="none" stroke="currentColor" stroke-width="2" stroke-linejoin="round" aria-hidden="true"><path d="M12 3 2 8.5 12 14l10-5.5L12 3z"/><path d="m2 13.5 10 5.5 10-5.5"/></svg>';

const ANALYSIS_STEPS = [
  ['render', 'Rendu de la page'],
  ['binarize', "Nettoyage de l'image"],
  ['frame', 'Détection du cadre'],
  ['ticks', 'Détection des graduations'],
  ['ocr', 'Lecture des nombres'],
  ['place', 'Lecture du lieu (zone Lambert)'],
];
const GEOREF_STEPS = [
  ['render', 'Rendu de la page'],
  ['crosses', 'Recherche des croisillons'],
  ['geotiff', 'Écriture du GeoTIFF'],
  ['overlay', 'Préparation de la carte'],
  ['points', 'Points de calage'],
];

/* ---------- petits outils ---------- */

function el(tag, props, ...children) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(props || {})) {
    if (value === null || value === undefined || value === false) continue;
    if (key === 'class') node.className = value;
    else if (key.startsWith('on')) node.addEventListener(key.slice(2), value);
    else if (key === 'html') node.innerHTML = value;
    else node.setAttribute(key, value === true ? '' : value);
  }
  for (const child of children.flat()) {
    if (child === null || child === undefined || child === false) continue;
    node.append(child.nodeType ? child : document.createTextNode(String(child)));
  }
  return node;
}

function svg(tag, attrs) {
  const node = document.createElementNS(SVG_NS, tag);
  for (const [key, value] of Object.entries(attrs || {})) node.setAttribute(key, value);
  return node;
}

const fr = (value, digits = 2) =>
  Number(value).toLocaleString('fr-FR', { maximumFractionDigits: digits });

const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

async function api(path, options) {
  const response = await fetch(path, options);
  let data = null;
  try { data = await response.json(); } catch (error) { /* pas de JSON */ }
  if (!response.ok) throw new Error((data && data.error) || `Erreur ${response.status}`);
  return data;
}

const fileUrl = (name, download) =>
  `/api/jobs/${state.job.id}/files/${encodeURIComponent(name)}${download ? '?download=1' : ''}`;

function parseNumber(text) {
  const cleaned = String(text).replace(/[\s .,]/g, '');
  if (!/^\d+$/.test(cleaned)) return null;
  return parseInt(cleaned, 10);
}

function axisName(axis) {
  return axis === 'x' ? 'X (Est)' : 'Y (Nord)';
}

/* ---------- état du lecteur de nombres ---------- */

async function refreshStatus() {
  try {
    state.status = await api('/api/status');
  } catch (error) {
    return;
  }
  const pill = document.getElementById('reader-pill');
  const reader = state.status.reader.state;
  if (reader === 'ready') {
    pill.className = 'pill pill-ok';
    pill.textContent = 'Lecture des nombres : prête';
  } else if (reader === 'loading') {
    pill.className = 'pill pill-wait';
    pill.textContent = 'Lecture des nombres : chargement…';
    setTimeout(refreshStatus, 3000);
  } else {
    pill.className = 'pill pill-off';
    pill.textContent = 'Lecture des nombres : indisponible (saisie à la main)';
    if (state.status.reader.error) pill.title = state.status.reader.error;
  }
}

/* ---------- accueil ---------- */

function renderHome(message) {
  stopPolling();
  destroyMap();
  // Rien n'est gardé : quitter un plan l'efface de l'ordinateur (copie
  // déposée et résultats). Le serveur efface aussi les restes au démarrage.
  if (state.job) {
    fetch(`/api/jobs/${state.job.id}`, { method: 'DELETE' }).catch(() => {});
  }
  state.job = null;
  if (location.hash) history.replaceState(null, '', location.pathname);

  const input = el('input', {
    type: 'file', accept: '.pdf,.png,.jpg,.jpeg,.tif,.tiff,.bmp', hidden: true,
    onchange: () => { if (input.files[0]) upload(input.files[0]); },
  });

  const drop = el('div', { class: 'drop', role: 'button', tabindex: '0', onclick: () => input.click() },
    el('div', { html: '<svg viewBox="0 0 24 24" width="44" height="44" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"><path d="M12 16V4M7 9l5-5 5 5"/><path d="M4 16v3a1 1 0 0 0 1 1h14a1 1 0 0 0 1-1v-3"/></svg>' }),
    el('strong', {}, 'Glissez un plan cadastral ici'),
    el('span', { class: 'muted' }, 'ou cliquez pour choisir un fichier — PDF, PNG, JPG ou TIFF'),
  );
  drop.addEventListener('keydown', (event) => { if (event.key === 'Enter' || event.key === ' ') input.click(); });
  drop.addEventListener('dragover', (event) => { event.preventDefault(); drop.classList.add('over'); });
  drop.addEventListener('dragleave', () => drop.classList.remove('over'));
  drop.addEventListener('drop', (event) => {
    event.preventDefault();
    drop.classList.remove('over');
    const file = event.dataTransfer.files[0];
    if (file) upload(file);
  });

  app.replaceChildren(
    el('div', { class: 'home' },
      el('h1', {}, 'Géoréférencer un plan cadastral'),
      el('p', { class: 'lead' },
        "Le plan est analysé sur cet ordinateur : cadre, graduations, lecture des coordonnées, puis placement sur la carte."),
      message ? el('p', { class: 'note note-bad' }, message) : null,
      drop,
      input,
      el('p', { class: 'muted small', style: 'margin-top:14px' },
        'Aucun plan n’est conservé : chaque plan et ses résultats sont effacés de l’ordinateur dès que vous passez au suivant ou fermez la plateforme.'),
      el('footer', { class: 'credits' },
        el('span', { class: 'muted' }, 'Plateforme développée par'),
        ...AUTHORS.flatMap(([name, url], index) => [
          index ? el('span', { class: 'muted' }, 'et') : null,
          el('a', {
            class: 'author', href: url, target: '_blank', rel: 'noopener noreferrer',
            title: `Profil LinkedIn de ${name} (nouvel onglet)`,
          }, el('span', { class: 'author-icon', html: LINKEDIN_ICON }), name),
        ]),
      ),
    ),
  );
}

/* Affiché tout de suite : au démarrage, le serveur peut mettre quelques
   secondes à répondre pendant que le lecteur de nombres se charge. */
function renderSending(name) {
  app.replaceChildren(
    el('div', { class: 'progress' },
      el('h1', {}, name),
      el('p', { class: 'note note-info', style: 'margin-top:16px' },
        'Envoi du plan… Si le lecteur de nombres est encore en train de se charger, cela peut prendre une vingtaine de secondes.'),
    ),
  );
}

async function upload(file) {
  renderSending(file.name);
  try {
    const job = await api(`/api/jobs?name=${encodeURIComponent(file.name)}`, { method: 'POST', body: file });
    startJob(job);
  } catch (error) {
    renderHome(`Impossible de déposer ce fichier : ${error.message}`);
  }
}

function startJob(job) {
  Object.assign(state, {
    job, values: {}, points: [], mode: 'ticks', solution: null, hot: null,
    autoTried: false, autoDone: false, loaded: false, saved: null,
    epsg: (state.status && state.status.default_epsg) || 26191,
    phase: 'analysis', startedAt: Date.now(),
  });
  // L'identifiant dans l'adresse permet de retrouver le plan après un rechargement.
  history.replaceState(null, '', `#${job.id}`);
  renderProgress();
  startPolling();
}

function resumeJob(id) {
  startJob({ id, name: 'Reprise du plan…', status: 'analyzing', stage: null });
}

/* ---------- suivi ---------- */

function startPolling() {
  stopPolling();
  state.poll = setInterval(pollJob, 900);
  pollJob();
}

function stopPolling() {
  if (state.poll) clearInterval(state.poll);
  state.poll = null;
}

async function pollJob() {
  if (!state.job) return;
  let job;
  try {
    job = await api(`/api/jobs/${state.job.id}`);
  } catch (error) {
    stopPolling();
    renderHome(error.message);
    return;
  }
  if (!state.job || job.id !== state.job.id) return;
  state.job = job;

  if (job.status === 'analyzing' || job.status === 'georeferencing') {
    renderProgress();
    return;
  }

  stopPolling();

  if (job.status === 'error') {
    renderHome(`L'analyse de « ${job.name} » a échoué : ${job.error}`);
    return;
  }
  loadInputs(job);

  if (job.status === 'done') {
    renderResult();
    return;
  }

  // status === 'review'
  if (job.analysis.auto && !state.autoTried && !job.georef_error && !job.result) {
    state.autoTried = true;
    state.autoDone = true;
    georeference();
    return;
  }
  state.autoDone = false;
  renderReview();
}

/* Remplit une fois l'écran de vérification : nombres lus par l'analyse, puis,
   si le plan a déjà été géoréférencé, ce qui avait été saisi à ce moment-là.
   Fait aussi pour un plan rouvert directement sur son résultat. */
function loadInputs(job) {
  if (state.loaded || !job.analysis) return;
  state.loaded = true;

  for (const tick of job.analysis.ticks) state.values[tick.id] = tick.value;
  state.solution = job.analysis.proposal;
  state.mode = job.analysis.frame.found ? 'ticks' : 'points';

  // Zone Lambert lue d'après les lieux écrits sur le plan (sinon zone par défaut).
  const zone = job.analysis.zone || {};
  if (zone.epsg) state.epsg = zone.epsg;

  const inputs = job.inputs;
  if (inputs && inputs.epsg) state.epsg = inputs.epsg;
  if (inputs && inputs.points && inputs.points.length) {
    state.mode = 'points';
    state.points = inputs.points.map((p) => ({ x: p.x, y: p.y, X: String(p.X), Y: String(p.Y) }));
  } else if (inputs && inputs.values) {
    Object.assign(state.values, inputs.values);
  }
  if (job.result) state.solution = job.result.solution;
}

function renderProgress() {
  const job = state.job;
  const georef = job.status === 'georeferencing';
  const steps = georef ? GEOREF_STEPS : ANALYSIS_STEPS;
  const current = steps.findIndex(([code]) => code === job.stage);
  const seconds = Math.round((Date.now() - state.startedAt) / 1000);

  let waiting = null;
  if (job.stage === 'reader') waiting = 'Chargement du lecteur de nombres (une vingtaine de secondes au démarrage)…';
  else if (job.stage === 'queued') waiting = 'En attente…';

  app.replaceChildren(
    el('div', { class: 'progress' },
      el('h1', {}, job.name),
      el('div', { class: 'muted' }, `${georef ? 'Géoréférencement' : 'Analyse'} en cours — ${seconds} s`),
      waiting ? el('p', { class: 'note note-info', style: 'margin-top:16px' }, waiting) : null,
      el('ul', { class: 'steps' },
        steps.map(([, label], index) => {
          const cls = current < 0 ? '' : index < current ? 'done' : index === current ? 'now' : '';
          return el('li', { class: cls }, el('span', { class: 'dot' }, index < current && current >= 0 ? '✓' : ''), label);
        })),
    ),
  );
}

/* ---------- vérification ---------- */

function payload() {
  if (state.mode === 'points') {
    const points = state.points
      .map((p) => ({ x: p.x, y: p.y, X: parseNumber(p.X), Y: parseNumber(p.Y) }))
      .filter((p) => p.X !== null && p.Y !== null);
    return { points, epsg: state.epsg };
  }
  return { values: state.values, epsg: state.epsg };
}

function scheduleCheck(delay = 350) {
  clearTimeout(state.checkTimer);
  state.checkTimer = setTimeout(runCheck, delay);
}

async function runCheck() {
  if (!state.job) return;
  let solution;
  try {
    solution = await api(`/api/jobs/${state.job.id}/check`, {
      method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(payload()),
    });
  } catch (error) {
    solution = { ok: false, reason: 'exception', message: error.message, warnings: [] };
  }
  // Réponse arrivée après avoir quitté l'écran de vérification (corrections annulées…).
  if (!state.viewer) return;
  state.solution = solution;
  updateReviewStatus();
  if (state.viewer) state.viewer.draw();
}

function reasonText(solution) {
  switch (solution.reason) {
    case 'no_frame': return "Le cadre du plan n'a pas été trouvé : utilisez les points manuels.";
    case 'not_enough_ticks': return 'Pas assez de graduations avec un nombre : il en faut au moins 2 sur un axe et 1 sur l’autre.';
    case 'axis_direction': return 'Les nombres ne vont pas dans le bon sens : X doit croître vers la droite et Y vers le haut. Un nombre est sans doute faux.';
    case 'not_enough_points': return 'Placez au moins 2 points et saisissez leurs coordonnées X et Y.';
    case 'points_too_close': return 'Les points sont trop proches les uns des autres.';
    case 'exception': return `Erreur de calcul : ${solution.message || 'inconnue'}`;
    default: return 'Calage impossible avec ces données.';
  }
}

function warningNote(warning) {
  switch (warning.code) {
    case 'scale_mismatch':
      return ['warn', `L’échelle diffère de ${fr(warning.percent)} % entre X et Y : un nombre est probablement mal lu.`];
    case 'single_tick':
      return ['warn', `Une seule graduation en ${axisName(warning.axis)} : l’échelle est reprise de l’autre axe. Vérifiez bien ce nombre.`];
    case 'excluded_ticks':
      return ['warn', `${warning.ids.length} graduation(s) écartée(s) en ${axisName(warning.axis)} : leur nombre ne s’aligne pas avec les autres.`];
    case 'ambiguous_axis':
      return ['warn', `En ${axisName(warning.axis)}, impossible de dire quel nombre est faux : corrigez ou videz le nombre douteux.`];
    case 'unchecked_axis':
      return ['info', `Deux graduations seulement en ${axisName(warning.axis)} : le contrôle se fait par l’égalité des échelles X et Y.`];
    case 'frame_shape':
      return ['warn', `Le cadre détecté n’est pas un rectangle régulier (bords opposés écartés de ${fr(warning.degrees)}°) : un bord est peut-être mal placé. Regardez le cadre rouge sur le plan ; s’il est faux, utilisez les points manuels.`];
    case 'unchecked_points':
      return ['warn', 'Deux points seulement : aucun contrôle possible. Ajoutez-en un troisième pour vérifier.'];
    case 'point_residual':
      return ['warn', `Un point s’écarte de ${fr(warning.max_m)} m des autres : vérifiez les coordonnées saisies.`];
    case 'axis_direction':
      return ['bad', 'Les nombres ne vont pas dans le bon sens (X vers la droite, Y vers le haut).'];
    default:
      return ['info', warning.code];
  }
}

function tickStatus(tick) {
  const value = state.values[tick.id];
  if (value === null || value === undefined) return ['s-none', tick.text ? 'pas de nombre lu' : 'pas de nombre'];
  const solution = state.solution;
  const axis = solution && solution.axes && solution.axes[tick.kind];
  if (!axis) return ['s-none', ''];
  if (axis.used.includes(tick.id)) {
    const residual = axis.residuals[tick.id];
    if (axis.source === 'scale_from_other_axis') return ['s-used', 'utilisée (seule sur cet axe)'];
    return ['s-used', `utilisée · écart ${fr(residual ? residual.px : 0, 1)} px`];
  }
  if (axis.excluded.includes(tick.id)) return ['s-out', 'écartée : ne s’aligne pas avec les autres'];
  return ['s-none', ''];
}

function tickColor(tick) {
  const [cls] = tickStatus(tick);
  return cls === 's-used' ? '#17803d' : cls === 's-out' ? '#ea580c' : '#8492a0';
}

function renderReview() {
  destroyMap();
  const job = state.job;

  state.viewer = buildViewer();
  const side = el('div', { class: 'side', id: 'side' });
  app.replaceChildren(el('div', { class: 'work' }, state.viewer.root, side));

  // Venu d'un résultat (« Corriger les nombres », ou changement de zone qui a
  // échoué) : on peut y revenir tel quel, sans rien recalculer.
  const canCancel = Boolean(state.saved && job.result);

  side.append(
    ...(canCancel
      ? [el('button', { class: 'btn-link back-link', onclick: cancelCorrections }, '← Retour au résultat, sans rien changer')]
      : []),
    el('h1', {}, job.name),
    el('div', { class: 'muted small' }, canCancel
      ? 'Correction : le résultat actuel est gardé tant que vous ne relancez pas le géoréférencement.'
      : 'Vérification avant géoréférencement'),
    el('div', { id: 'notes', style: 'margin-top:12px' }),
    el('div', { class: 'seg' },
      el('button', { id: 'seg-ticks', onclick: () => setMode('ticks') }, 'Graduations'),
      el('button', { id: 'seg-points', onclick: () => setMode('points') }, 'Points manuels'),
    ),
    el('div', { id: 'mode-body' }),
    zoneField((code) => { state.epsg = code; }),
    el('div', { class: 'actions' },
      el('button', { class: 'btn btn-primary', id: 'go', onclick: georeference },
        canCancel ? 'Refaire le géoréférencement' : 'Géoréférencer'),
      canCancel ? el('button', { class: 'btn', onclick: cancelCorrections }, 'Annuler les corrections') : null,
      el('button', { class: 'btn', onclick: () => renderHome() }, 'Nouveau plan'),
    ),
  );

  renderModeBody();
  updateReviewStatus();
  // Recalcule le calage à partir de ce qui est affiché, pour que les états des
  // graduations correspondent toujours aux nombres visibles.
  scheduleCheck(0);
  // L'écran peut avoir changé avant que le navigateur ne redessine (onglet masqué).
  const viewer = state.viewer;
  requestAnimationFrame(() => { if (state.viewer === viewer) viewer.fit(); });
}

/* D'où vient la zone affichée : lieu lu sur le plan, ou zone par défaut. */
function zoneOrigin() {
  const zone = (state.job && state.job.analysis && state.job.analysis.zone) || {};
  if (zone.epsg && zone.epsg !== state.epsg) {
    return { fromPlan: false, text: 'Zone changée à la main : l’analyse du plan indiquait une autre zone.' };
  }
  if (zone.epsg && zone.reason === 'place' && zone.places && zone.places.length) {
    const names = zone.places.map((p) => `« ${p.name} » (${fr(p.km, 0)} km)`).join(', ');
    return { fromPlan: true, text: `Choisie d’après le lieu écrit sur le plan : ${names}.` };
  }
  if (zone.epsg && zone.reason === 'position') {
    return { fromPlan: true,
      text: 'Aucun lieu lu sur le plan : c’est la seule zone qui place le plan sur la terre ferme, près de localités marocaines.' };
  }
  if (zone.epsg && zone.reason === 'default') {
    return { fromPlan: false,
      text: 'Aucun lieu lu sur le plan : zone 1 retenue, le plan y tombe bien au Maroc. À vérifier si le plan est dans le sud.' };
  }
  if (zone.reason === 'no_plausible_zone') {
    return { fromPlan: false, text: 'Aucune zone ne place ce plan au Maroc : vérifiez les nombres lus.' };
  }
  return { fromPlan: false, text: 'Zone par défaut, à vérifier.' };
}

function zoneField(onChange) {
  const zones = (state.status && state.status.zones) || [];
  const hint = el('div', { class: 'small muted', style: 'margin-top:4px' }, zoneOrigin().text);
  const select = el('select', {
    onchange: () => {
      onChange(parseInt(select.value, 10));
      hint.textContent = zoneOrigin().text;
    },
  }, zones.map((zone) => el('option', { value: zone.epsg, selected: zone.epsg === state.epsg },
    `${zone.label} (EPSG:${zone.epsg})`)));
  return el('div', { class: 'field' }, el('label', {}, 'Zone Lambert'), select, hint);
}

function setMode(mode) {
  state.mode = mode;
  renderModeBody();
  scheduleCheck(0);
}

function renderModeBody() {
  const body = document.getElementById('mode-body');
  const analysis = state.job.analysis;
  document.getElementById('seg-ticks').className = state.mode === 'ticks' ? 'on' : '';
  document.getElementById('seg-points').className = state.mode === 'points' ? 'on' : '';
  state.viewer.setAdding(state.mode === 'points');

  if (state.mode === 'points') {
    body.replaceChildren(
      el('p', { class: 'small muted' },
        'Zoomez sur le plan, cliquez sur un croisillon ou une graduation dont vous connaissez les coordonnées, puis saisissez X et Y. Deux points suffisent, quatre sont conseillés.'),
      el('div', { id: 'points-list' }),
    );
    renderPoints();
    return;
  }

  const group = (kind, title) => {
    const ticks = analysis.ticks.filter((tick) => tick.kind === kind);
    return [
      el('h2', {}, title),
      ...(ticks.length
        ? ticks.map(tickRow)
        : [el('p', { class: 'small muted' }, 'Aucune graduation détectée sur ces bords.')]),
    ];
  };

  body.replaceChildren(
    ...group('x', 'Est (X) — bords bas et haut'),
    ...group('y', 'Nord (Y) — bords gauche et droit'),
  );
}

function tickRow(tick) {
  const value = state.values[tick.id];
  const input = el('input', {
    type: 'text', inputmode: 'numeric', placeholder: 'nombre',
    value: value === null || value === undefined ? '' : String(value),
    'aria-label': `Nombre de la graduation ${tick.id}`,
  });
  input.addEventListener('input', () => {
    state.values[tick.id] = parseNumber(input.value);
    scheduleCheck();
  });
  input.addEventListener('focus', () => {
    state.hot = tick.id;
    state.viewer.centerOn(tick.x, tick.y);
  });

  const row = el('div', { class: 'tick-row', id: `row-${tick.id}` },
    el('img', { src: fileUrl(tick.strip), alt: 'Extrait du plan autour de la graduation', loading: 'lazy' }),
    el('div', {}, input, el('div', { class: 'tick-state', id: `st-${tick.id}` })),
  );
  row.addEventListener('mouseenter', () => { state.hot = tick.id; state.viewer.draw(); });
  row.addEventListener('mouseleave', () => { state.hot = null; state.viewer.draw(); });
  return row;
}

function renderPoints() {
  const list = document.getElementById('points-list');
  if (!list) return;

  if (!state.points.length) {
    list.replaceChildren(el('p', { class: 'note note-info' }, 'Aucun point pour l’instant : cliquez sur le plan.'));
    return;
  }

  list.replaceChildren(...state.points.map((point, index) => {
    const xInput = el('input', { type: 'text', inputmode: 'numeric', placeholder: 'X (Est)', value: point.X });
    const yInput = el('input', { type: 'text', inputmode: 'numeric', placeholder: 'Y (Nord)', value: point.Y });
    xInput.addEventListener('input', () => { point.X = xInput.value; scheduleCheck(); });
    yInput.addEventListener('input', () => { point.Y = yInput.value; scheduleCheck(); });
    xInput.addEventListener('focus', () => state.viewer.centerOn(point.x, point.y));
    return el('div', { class: 'point-row' },
      el('span', { class: 'num' }, index + 1),
      xInput,
      yInput,
      el('button', {
        class: 'btn btn-small', title: 'Supprimer ce point',
        onclick: () => { state.points.splice(index, 1); renderPoints(); state.viewer.draw(); scheduleCheck(0); },
      }, '×'),
    );
  }));
}

function addPoint(x, y) {
  state.points.push({ x, y, X: '', Y: '' });
  renderPoints();
  state.viewer.draw();
  scheduleCheck(0);
  const inputs = document.querySelectorAll('#points-list .point-row:last-child input');
  if (inputs[0]) inputs[0].focus({ preventScroll: false });
}

function updateReviewStatus() {
  const notes = document.getElementById('notes');
  if (!notes) return;
  const job = state.job;
  const solution = state.solution || { ok: false, reason: 'no_frame', warnings: [] };
  const items = [];

  if (job.georef_error) {
    items.push(el('p', { class: 'note note-bad' }, `Le géoréférencement a échoué. ${reasonText(job.georef_error)}`));
  }
  if (!job.analysis.frame.found) {
    items.push(el('p', { class: 'note note-warn' },
      "Le cadre du plan n'a pas été trouvé automatiquement. Placez des points à la main."));
  } else if (state.mode === 'ticks' && job.analysis.reader === null) {
    items.push(el('p', { class: 'note note-info' },
      'La lecture automatique des nombres est indisponible : saisissez les nombres des graduations.'));
  }

  if (solution.ok) {
    const metres = solution.metres_per_pixel.mean;
    items.push(el('p', { class: 'note note-ok' },
      `Calage possible — 1 pixel = ${fr(metres * 100)} cm, rotation du scan ${fr(solution.rotation_deg)}°.`));
  } else {
    items.push(el('p', { class: 'note note-warn' }, reasonText(solution)));
  }

  for (const warning of solution.warnings || []) {
    const [level, text] = warningNote(warning);
    if (warning.code === 'axis_direction' && !solution.ok) continue;
    items.push(el('p', { class: `note note-${level}` }, text));
  }

  notes.replaceChildren(...items);

  for (const tick of job.analysis.ticks) {
    const cell = document.getElementById(`st-${tick.id}`);
    if (!cell) continue;
    const [cls, text] = tickStatus(tick);
    cell.className = `tick-state ${cls}`;
    cell.textContent = text;
  }

  const go = document.getElementById('go');
  if (go) go.disabled = !solution.ok;
}

/* ---------- visionneuse du plan ---------- */

function buildViewer() {
  const analysis = state.job.analysis;
  const scale = analysis.image.preview_scale;          // pixels d'aperçu = pixels réels × scale
  const width = Math.round(analysis.image.width * scale);
  const height = Math.round(analysis.image.height * scale);

  const image = el('img', { src: fileUrl(analysis.image.preview), width, height, alt: 'Plan déposé', draggable: 'false' });
  const overlay = svg('svg', { width, height, viewBox: `0 0 ${width} ${height}` });
  const stage = el('div', { class: 'stage' }, image, overlay);
  const hint = el('div', { class: 'viewer-hint' });
  const view = { s: 1, x: 0, y: 0 };

  const root = el('div', { class: 'viewer' }, stage,
    el('div', { class: 'viewer-tools' },
      el('button', { class: 'btn', title: 'Zoomer', onclick: () => zoomCentre(1.4) }, '+'),
      el('button', { class: 'btn', title: 'Dézoomer', onclick: () => zoomCentre(1 / 1.4) }, '−'),
      el('button', { class: 'btn', title: 'Voir tout le plan', onclick: () => fit() }, '⤢'),
    ),
    hint,
  );

  function apply() {
    stage.style.transform = `translate(${view.x}px, ${view.y}px) scale(${view.s})`;
    draw();
  }

  function fit() {
    const box = root.getBoundingClientRect();
    if (!box.width || !box.height) return;
    view.s = Math.min(box.width / width, box.height / height) * 0.96;
    view.x = (box.width - width * view.s) / 2;
    view.y = (box.height - height * view.s) / 2;
    apply();
  }

  function zoomAt(cx, cy, factor) {
    const next = Math.min(14, Math.max(0.05, view.s * factor));
    view.x = cx - (cx - view.x) * (next / view.s);
    view.y = cy - (cy - view.y) * (next / view.s);
    view.s = next;
    apply();
  }

  function zoomCentre(factor) {
    const box = root.getBoundingClientRect();
    zoomAt(box.width / 2, box.height / 2, factor);
  }

  function centerOn(fullX, fullY) {
    const box = root.getBoundingClientRect();
    const minimum = Math.min(1.2, 14);
    if (view.s < minimum) view.s = minimum;
    view.x = box.width / 2 - fullX * scale * view.s;
    view.y = box.height / 2 - fullY * scale * view.s;
    apply();
  }

  function setAdding(on) {
    root.classList.toggle('adding', on);
    hint.textContent = on
      ? 'Cliquez sur le plan pour placer un point. Molette pour zoomer, glisser pour déplacer.'
      : 'Molette pour zoomer, glisser pour déplacer.';
  }

  function draw() {
    const k = 1 / view.s;   // garde une taille constante à l'écran
    overlay.replaceChildren();

    if (analysis.frame.found) {
      overlay.append(svg('polygon', {
        points: analysis.frame.points.map(([x, y]) => `${x * scale},${y * scale}`).join(' '),
        fill: 'none', stroke: '#dc2626', 'stroke-width': 2 * k, 'stroke-opacity': 0.85,
      }));
    }

    if (state.mode === 'ticks') {
      for (const tick of analysis.ticks) {
        const hot = state.hot === tick.id;
        const cx = tick.x * scale;
        const cy = tick.y * scale;
        overlay.append(svg('circle', {
          cx, cy, r: (hot ? 10 : 6.5) * k, fill: tickColor(tick), 'fill-opacity': hot ? 1 : 0.9,
          stroke: '#ffffff', 'stroke-width': 2 * k,
        }));
        const value = state.values[tick.id];
        if (hot && value !== null && value !== undefined) {
          const label = svg('text', {
            x: cx + 14 * k, y: cy - 10 * k, 'font-size': 14 * k, 'font-weight': 700, fill: '#17212b',
            stroke: '#ffffff', 'stroke-width': 4 * k, 'paint-order': 'stroke',
          });
          label.textContent = String(value);
          overlay.append(label);
        }
      }
    }

    state.points.forEach((point, index) => {
      const cx = point.x * scale;
      const cy = point.y * scale;
      const arm = 11 * k;
      for (const [x1, y1, x2, y2] of [[cx - arm, cy, cx + arm, cy], [cx, cy - arm, cx, cy + arm]]) {
        overlay.append(svg('line', { x1, y1, x2, y2, stroke: '#ffffff', 'stroke-width': 5 * k, 'stroke-linecap': 'round' }));
        overlay.append(svg('line', { x1, y1, x2, y2, stroke: '#1d4ed8', 'stroke-width': 2.2 * k, 'stroke-linecap': 'round' }));
      }
      const label = svg('text', {
        x: cx + 13 * k, y: cy - 9 * k, 'font-size': 14 * k, 'font-weight': 700, fill: '#1d4ed8',
        stroke: '#ffffff', 'stroke-width': 4 * k, 'paint-order': 'stroke',
      });
      label.textContent = String(index + 1);
      overlay.append(label);
    });
  }

  root.addEventListener('wheel', (event) => {
    event.preventDefault();
    const box = root.getBoundingClientRect();
    zoomAt(event.clientX - box.left, event.clientY - box.top, event.deltaY < 0 ? 1.25 : 1 / 1.25);
  }, { passive: false });

  let drag = null;
  root.addEventListener('pointerdown', (event) => {
    if (event.target.closest('.viewer-tools')) return;
    drag = { x: event.clientX, y: event.clientY, vx: view.x, vy: view.y, moved: false };
    root.setPointerCapture(event.pointerId);
    root.classList.add('dragging');
  });
  root.addEventListener('pointermove', (event) => {
    if (!drag) return;
    const dx = event.clientX - drag.x;
    const dy = event.clientY - drag.y;
    if (Math.abs(dx) + Math.abs(dy) > 4) drag.moved = true;
    if (drag.moved) {
      view.x = drag.vx + dx;
      view.y = drag.vy + dy;
      apply();
    }
  });
  root.addEventListener('pointerup', (event) => {
    if (!drag) return;
    const wasClick = !drag.moved;
    drag = null;
    root.classList.remove('dragging');
    if (wasClick && state.mode === 'points') {
      const box = root.getBoundingClientRect();
      const px = (event.clientX - box.left - view.x) / view.s;
      const py = (event.clientY - box.top - view.y) / view.s;
      if (px >= 0 && py >= 0 && px <= width && py <= height) addPoint(px / scale, py / scale);
    }
  });
  root.addEventListener('pointercancel', () => { drag = null; root.classList.remove('dragging'); });

  return { root, fit, draw, centerOn, setAdding };
}

/* ---------- géoréférencement ---------- */

async function georeference() {
  clearTimeout(state.checkTimer);
  try {
    state.job = await api(`/api/jobs/${state.job.id}/georef`, {
      method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(payload()),
    });
  } catch (error) {
    state.autoDone = false;
    state.job.georef_error = { ok: false, reason: 'exception', message: error.message };
    renderReview();
    return;
  }
  state.startedAt = Date.now();
  renderProgress();
  startPolling();
}

/* ---------- résultat ---------- */

function destroyMap() {
  if (state.map) {
    state.map.remove();
    state.map = null;
  }
  state.viewer = null;
}

function renderResult() {
  destroyMap();
  const job = state.job;
  const result = job.result;
  state.epsg = result.epsg;
  state.saved = null;

  const mapNode = el('div', { id: 'map' });
  const opacity = el('input', { type: 'range', min: '0', max: '100', value: String(state.opacity) });
  const opacityValue = el('span', { class: 'range-value' }, `${state.opacity} %`);
  const light = el('input', { type: 'checkbox' });

  // Fond de carte : Google satellite hybride (photo + noms) par défaut ; le
  // choix se fait sur la carte elle-même (voir baseSwitcher).
  if (!BASE_LAYERS[state.base]) state.base = 'google';

  // Deux façons de voir le plan : la feuille telle qu'elle a été scannée,
  // papier blanc compris (par défaut), ou ses traits seuls (papier transparent).
  // Pour un plan géoréférencé avant l'ajout de cet affichage, le fichier
  // n'existe pas encore : le serveur le fabrique à la première demande.
  const fullName = result.files.overlay_full || `overlay_full_epsg${result.epsg}.png`;
  const showFull = state.look === 'full';
  const lookLines = el('input', { type: 'radio', name: 'look', checked: !showFull });
  const lookFull = el('input', { type: 'radio', name: 'look', checked: showFull });
  const lookNote = el('span', { class: 'muted small' });
  light.disabled = showFull;

  const bar = el('div', { class: 'map-bar' },
    el('span', { class: 'map-group' },
      el('span', { class: 'muted' }, 'Plan cadastral :'),
      el('label', {}, lookFull, 'Plan complet, noir et blanc'),
      el('label', {}, lookLines, 'Traits seuls'),
      lookNote,
    ),
    el('span', { class: 'map-group' },
      el('label', {}, 'Opacité', opacity, opacityValue),
      el('label', {}, light, 'Encre claire'),
    ),
  );

  const side = el('div', { class: 'side' });
  app.replaceChildren(el('div', { class: 'work' }, el('div', { class: 'map-wrap' }, mapNode, bar), side));

  fillResultSide(side, result);

  if (!window.L) {
    mapNode.append(el('p', { class: 'note note-warn', style: 'margin:16px' },
      'La carte ne peut pas s’afficher (pas de connexion internet). Les fichiers sont tout de même prêts à être téléchargés.'));
  } else {
    const bounds = [[result.bounds.south, result.bounds.west], [result.bounds.north, result.bounds.east]];
    const map = L.map(mapNode, { zoomSnap: 0.25 });
    const tiles = {};
    for (const [code, base] of Object.entries(BASE_LAYERS)) tiles[code] = L.tileLayer(base.url, base.options);
    tiles[state.base].addTo(map);
    const layer = L.imageOverlay(
      fileUrl(showFull ? fullName : result.files.overlay),
      bounds, { opacity: state.opacity / 100, interactive: false }).addTo(map);
    if (showFull && !result.files.overlay_full) lookNote.textContent = 'préparation…';
    L.rectangle(bounds, { color: '#dc2626', weight: 1, fill: false, dashArray: '4 4' }).addTo(map);
    L.control.scale({ imperial: false, position: 'bottomright' }).addTo(map);
    map.fitBounds(bounds, { padding: [30, 30] });
    baseSwitcher(map, tiles);
    state.map = map;

    opacity.addEventListener('input', () => {
      state.opacity = Number(opacity.value);
      opacityValue.textContent = `${state.opacity} %`;
      layer.setOpacity(state.opacity / 100);
    });
    light.addEventListener('change', () => layer.getElement().classList.toggle('ink-light', light.checked));

    const applyLook = () => {
      const full = lookFull.checked;
      state.look = full ? 'full' : 'lines';
      lookNote.textContent = full && !result.files.overlay_full ? 'préparation…' : '';
      layer.setUrl(fileUrl(full ? fullName : result.files.overlay));
      // « Encre claire » inverse les couleurs : sans objet quand le papier est affiché.
      light.disabled = full;
      layer.getElement().classList.toggle('ink-light', !full && light.checked);
    };
    lookLines.addEventListener('change', applyLook);
    lookFull.addEventListener('change', applyLook);

    layer.on('load', () => {
      if (lookFull.checked) result.files.overlay_full = fullName;
      lookNote.textContent = '';
    });
    layer.on('error', () => {
      if (!lookFull.checked) return;
      lookLines.checked = true;
      applyLook();
      lookNote.textContent = 'Plan complet indisponible pour ce plan.';
    });
  }

  checkPlace(result);
}

/* Sélecteur de fond de carte posé sur la carte, comme dans Google Maps : la
   vignette en bas à gauche montre le fond vers lequel basculer d'un clic ;
   au survol (ou au clavier), tous les fonds s'affichent à côté. Les vignettes
   montrent l'endroit affiché, avec un peu plus de recul. */
function baseSwitcher(map, tiles) {
  const MAIN = 72;     // côté de la grande vignette, en pixels
  const OPTION = 56;   // côté des petites vignettes

  // Le fond proposé d'un clic : le plan depuis une photo, la photo depuis le plan.
  const other = () => (state.base === 'plan' ? 'google' : 'plan');

  // Tuiles du fond `code` autour du centre de la carte, deux niveaux de zoom
  // plus loin, réduites de moitié pour tenir dans une vignette de `size` pixels.
  function thumb(code, size) {
    const base = BASE_LAYERS[code];
    const zoom = Math.max(2, Math.min(base.options.maxNativeZoom || 18, Math.round(map.getZoom()) - 2));
    const centre = map.project(map.getCenter(), zoom);
    const left = centre.x - size;
    const top = centre.y - size;
    const subdomain = (base.options.subdomains || 'abc')[0];
    const images = [];
    for (let x = Math.floor(left / 256); x <= Math.floor((centre.x + size - 1) / 256); x += 1) {
      for (let y = Math.floor(top / 256); y <= Math.floor((centre.y + size - 1) / 256); y += 1) {
        images.push(el('img', {
          src: L.Util.template(base.url, { s: subdomain, x, y, z: zoom }),
          alt: '', draggable: 'false',
          style: `left:${(x * 256 - left) / 2}px;top:${(y * 256 - top) / 2}px`,
        }));
      }
    }
    return el('span', { class: 'basemap-thumb', style: `width:${size}px;height:${size}px` }, images);
  }

  const main = el('button', { type: 'button', class: 'basemap-main' });
  const list = el('div', { class: 'basemap-list', role: 'group', 'aria-label': 'Fond de carte' });
  const root = el('div', { class: 'basemaps' }, main, list);

  function fillMain() {
    const next = other();
    main.title = `Fond de carte : passer à ${BASE_LAYERS[next].label}`;
    main.setAttribute('aria-label', main.title);
    main.replaceChildren(
      thumb(next, MAIN),
      el('span', { class: 'basemap-name' }, el('span', { html: LAYERS_ICON }), BASE_LAYERS[next].short),
    );
  }

  function fillList() {
    list.replaceChildren(...Object.entries(BASE_LAYERS).map(([code, base]) => el('button', {
      type: 'button', class: code === state.base ? 'basemap-option on' : 'basemap-option',
      title: base.label, 'aria-pressed': String(code === state.base), onclick: () => choose(code),
    }, thumb(code, OPTION), el('span', {}, base.short))));
  }

  function choose(code) {
    if (code === state.base) return;
    map.removeLayer(tiles[state.base]);
    state.base = code;
    tiles[code].addTo(map);   // les fonds restent sous le plan (couche de tuiles)
    fillMain();
    fillList();
  }

  main.addEventListener('click', () => choose(other()));
  // Les petites vignettes ne sont préparées (et leurs tuiles chargées) qu'au
  // moment de les montrer.
  root.addEventListener('mouseenter', fillList);
  root.addEventListener('focusin', (event) => { if (!list.contains(event.target)) fillList(); });
  map.on('moveend', fillMain);
  fillMain();

  L.DomEvent.disableClickPropagation(root);
  L.DomEvent.disableScrollPropagation(root);
  const control = L.control({ position: 'bottomleft' });
  control.onAdd = () => root;
  control.addTo(map);
}

function fillResultSide(side, result) {
  const job = state.job;
  const solution = result.solution;
  const metres = solution.metres_per_pixel;

  let method;
  if (solution.mode === 'points') {
    method = `${solution.n_points} points placés à la main`;
  } else {
    method = `graduations : ${solution.axes.x.used.length} en X, ${solution.axes.y.used.length} en Y`;
  }

  // Croisillons « + » imprimés aux nœuds de la grille : affinage et contrôle.
  const crosses = result.crosses || {};
  const MODEL_NAMES = { affine: 'affine', homography: 'homographie', poly2: 'polynôme de degré 2' };
  let crossRow = null;
  if (crosses.used) {
    method += `, affiné sur ${crosses.points.length} croisillons imprimés (${MODEL_NAMES[crosses.model] || crosses.model})`;
    crossRow = ['Contrôle sur les croisillons',
      `écart médian ${fr(crosses.loo.median_cm, 0)} cm, max ${fr(crosses.loo.max_cm, 0)} cm `
      + `(avant affinage : ${fr(crosses.check.median_cm, 0)} cm)`];
  } else if (crosses.check) {
    crossRow = ['Contrôle sur les croisillons',
      `${crosses.check.crosses} croisillons : écart médian ${fr(crosses.check.median_cm, 0)} cm, `
      + `max ${fr(crosses.check.max_cm, 0)} cm`];
  } else if (solution.mode !== 'points') {
    crossRow = ['Contrôle sur les croisillons', 'aucun croisillon repéré'];
  }

  const rows = [
    ['Zone', `${result.zone} (EPSG:${result.epsg})`],
    ['Choix de la zone', zoneOrigin().text],
    ['Centre du plan', `X ${fr(result.centre.x, 1)} · Y ${fr(result.centre.y, 1)}`],
    ['Latitude, longitude', `${fr(result.centre.lat, 5)}°, ${fr(result.centre.lon, 5)}°`],
    ['Taille d’un pixel', `${fr(metres.mean * 100)} cm`],
    ['Rotation du scan', `${fr(solution.rotation_deg)}°`],
    ['Écart d’échelle X / Y', `${fr(solution.scale_mismatch_percent)} %`],
    ['Méthode', method],
    ...(crossRow ? [crossRow] : []),
  ];

  // Quand des croisillons ont été mesurés, ce sont eux qui contrôlent le
  // calage : l'avertissement « deux graduations seulement » n'a plus lieu d'être.
  const checkedOnCrosses = Boolean(crosses.used || crosses.check);
  const warnings = (solution.warnings || [])
    .filter((warning) => !(checkedOnCrosses && warning.code === 'unchecked_axis'))
    .map((warning) => {
    const [level, text] = warningNote(warning);
    return el('p', { class: `note note-${level}` }, text);
  });

  side.append(
    el('h1', {}, job.name),
    el('div', { class: 'muted small' }, `Géoréférencé en ${fr(result.seconds, 0)} s`),
    el('p', { class: 'note note-ok', style: 'margin-top:12px' },
      state.autoDone
        ? 'Calage automatique réussi. Vérifiez sur la carte que le plan tombe au bon endroit.'
        : 'Plan géoréférencé. Vérifiez sur la carte qu’il tombe au bon endroit.'),
    el('div', { id: 'place' }, el('p', { class: 'note note-info' }, 'Recherche du lieu correspondant…')),
    ...warnings,
    el('h2', {}, 'Résumé'),
    el('table', { class: 'facts' }, rows.map(([key, value]) => el('tr', {}, el('td', {}, key), el('td', {}, value)))),
    el('h2', {}, 'Téléchargements'),
    el('p', { class: 'note note-warn' },
      'Téléchargez ce dont vous avez besoin : ce plan et ses fichiers seront effacés de l’ordinateur dès que vous cliquerez sur « Nouveau plan » ou fermerez la plateforme.'),
    el('div', { class: 'downloads' },
      el('a', { href: fileUrl(result.files.geotiff, true) },
        el('span', {}, 'Plan géoréférencé (GeoTIFF, nord en haut)'), el('span', {}, 'Télécharger')),
      el('a', { href: fileUrl(result.files.points, true) },
        el('span', {}, 'Points de calage (GeoJSON)'), el('span', {}, 'Télécharger')),
    ),
    zoneField((code) => changeZone(code)),
    el('div', { class: 'actions' },
      el('button', {
        class: 'btn', onclick: () => { rememberResult(); state.autoDone = false; renderReview(); },
      }, 'Corriger les nombres'),
      el('button', { class: 'btn', onclick: () => renderHome() }, 'Nouveau plan'),
    ),
  );
}

/* Garde ce qui a donné le résultat affiché, avant d'aller le corriger :
   « Annuler les corrections » y revient sans rien recalculer. */
function rememberResult() {
  state.saved = {
    values: { ...state.values },
    points: state.points.map((point) => ({ ...point })),
    mode: state.mode,
    epsg: state.epsg,
    solution: state.solution,
    autoDone: state.autoDone,
  };
}

function cancelCorrections() {
  if (!state.saved || !state.job.result) return;
  clearTimeout(state.checkTimer);
  Object.assign(state, state.saved);
  state.job.georef_error = null;   // échec éventuel d'une tentative abandonnée
  renderResult();
}

function changeZone(code) {
  if (code === state.epsg) return;
  rememberResult();   // si le calage dans l'autre zone échoue, on peut revenir à celui-ci
  state.epsg = code;
  georeference();
}

/* Le lieu est demandé au service public Nominatim d'OpenStreetMap : seules la
   latitude et la longitude du centre du plan lui sont envoyées. */
async function reverseGeocode(lat, lon) {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), 9000);
  try {
    const response = await fetch(
      `https://nominatim.openstreetmap.org/reverse?format=jsonv2&zoom=12&accept-language=fr&lat=${lat}&lon=${lon}`,
      { signal: controller.signal, headers: { Accept: 'application/json' } });
    const data = await response.json();
    if (data.error) return { sea: true, inMorocco: false, name: '' };
    const address = data.address || {};
    const town = address.city || address.town || address.village || address.municipality || address.county;
    const name = [town, address.state || address.region, address.country].filter(Boolean).join(', ') || data.display_name;
    return { sea: false, inMorocco: ['ma', 'eh'].includes(address.country_code), name };
  } catch (error) {
    return { error: true };
  } finally {
    clearTimeout(timer);
  }
}

async function checkPlace(result) {
  const stillHere = () => state.job && state.job.result === result && document.getElementById('place');
  const here = result.zones[String(result.epsg)];
  const place = await reverseGeocode(here.lat, here.lon);
  if (!stillHere()) return;
  const box = document.getElementById('place');

  if (place.error) {
    box.replaceChildren(el('p', { class: 'note note-info' },
      'Lieu non vérifié : le service de recherche de lieux ne répond pas. Vérifiez à l’œil sur la carte.'));
    return;
  }
  if (place.inMorocco) {
    box.replaceChildren(el('p', { class: 'note note-ok' },
      `Lieu trouvé : ${place.name}. Comparez avec la mention « Située à » du plan.`));
    return;
  }

  const suggestions = el('div', { class: 'zone-suggest' }, el('span', { class: 'small muted' }, 'Recherche d’une zone plausible…'));
  box.replaceChildren(el('div', { class: 'note note-bad' },
    place.sea
      ? 'Avec cette zone, le plan tombe en mer : la zone est très probablement fausse.'
      : `Avec cette zone, le plan tombe hors du Maroc (${place.name}) : la zone est probablement fausse.`,
    suggestions));

  const found = [];
  for (const [code, zone] of Object.entries(result.zones)) {
    if (Number(code) === result.epsg) continue;
    await sleep(1100);   // une requête par seconde au plus, règle d'usage du service
    const other = await reverseGeocode(zone.lat, zone.lon);
    if (!stillHere()) return;
    if (other.inMorocco) found.push({ code: Number(code), label: zone.label, name: other.name });
  }

  // La zone est décidée avant le calage : ici, on ne la change jamais d'office
  // (le plan serait affiché deux fois). On propose seulement les autres zones.
  suggestions.replaceChildren(...(found.length
    ? found.map((zone) => el('button', { class: 'btn btn-small', onclick: () => changeZone(zone.code) },
      `Utiliser ${zone.label} → ${zone.name}`))
    : [el('span', { class: 'small' }, 'Aucune zone ne place ce plan au Maroc : vérifiez les nombres lus.')]));
}

/* ---------- démarrage ---------- */

window.addEventListener('dragover', (event) => event.preventDefault());
window.addEventListener('drop', (event) => event.preventDefault());
window.addEventListener('resize', () => { if (state.viewer && !state.map) state.viewer.fit(); });
document.getElementById('home-link').addEventListener('click', (event) => { event.preventDefault(); renderHome(); });
// Un lien vers un plan (#identifiant) ouvert dans une page déjà chargée.
window.addEventListener('hashchange', () => {
  const id = location.hash.slice(1);
  if (/^[0-9a-f]{12}$/.test(id) && (!state.job || state.job.id !== id)) resumeJob(id);
});

refreshStatus().then(() => {
  const id = location.hash.slice(1);
  if (/^[0-9a-f]{12}$/.test(id)) resumeJob(id);
  else renderHome();
});
