import {APP, RATINGS, RATING_KEYS, emptyResponse, missingRatings, hasStarted, cleanResponse, toCSV, parseImport} from './model.mjs';
import {createAccount, signIn, signOut, getSession, responseStorageKey, isValidEmail, isValidPassword} from './auth.mjs';
 
const $ = id => document.getElementById(id);
let clips = [], index = 0;
let responses = new Map(), storageBlocked = false;
let storageMessage = '';
let session = null;
let authMode = 'create';
let workspaceReady = false;
const video = $('video');
 
function notice(message) { $('notice').textContent = message; $('notice').hidden = !message; }
function current() { return clips[index]; }
function responseFor(id = current()?.id) { return responses.get(id) || emptyResponse(); }
function storageKey() { return responseStorageKey(session.email); }
function raterId() { return session?.email || ''; }
 
function showAuthError(message) {
  $('auth-error').textContent = message;
  $('auth-error').hidden = !message;
}
 
function setAuthMode(mode) {
  authMode = mode;
  const creating = mode === 'create';
  $('auth-tab-create').setAttribute('aria-selected', String(creating));
  $('auth-tab-signin').setAttribute('aria-selected', String(!creating));
  $('auth-panel').setAttribute('aria-labelledby', creating ? 'auth-tab-create' : 'auth-tab-signin');
  $('auth-title').textContent = creating ? 'Create an account to begin' : 'Sign in to continue';
  $('auth-submit').textContent = creating ? 'Create account' : 'Sign in';
  $('auth-confirm-field').hidden = !creating;
  $('auth-password').autocomplete = creating ? 'new-password' : 'current-password';
  $('auth-password-confirm').required = creating;
  $('auth-password-help').textContent = creating
    ? 'At least 8 characters. Accounts are stored only in this browser.'
    : 'Use the password you created on this device.';
  document.querySelector('.skip-link').setAttribute('href', '#auth-email');
  showAuthError('');
}
 
function showAuthScreen() {
  $('auth-screen').hidden = false;
  $('app-shell').hidden = true;
  setAuthMode(authMode);
  $('auth-email').focus();
}
 
function showWorkspace() {
  $('auth-screen').hidden = true;
  $('app-shell').hidden = false;
  $('account-email').textContent = session.email;
  document.querySelector('#app-shell .skip-link')?.focus({preventScroll: true});
}
 
function restore() {
  responses = new Map();
  storageBlocked = false;
  storageMessage = '';
  document.body.classList.remove('storage-error');
  try {
    const raw = localStorage.getItem(storageKey());
    if (!raw) {
      $('save-status').textContent = 'Responses save in this browser';
      return;
    }
    const state = JSON.parse(raw);
    if (state.schema_version !== 1 || !Array.isArray(state.responses)) throw new Error('Unrecognized saved data');
    responses = new Map(state.responses.filter(item => typeof item?.id === 'string').map(item => [item.id, cleanResponse(item.response)]));
    if (responses.size) $('save-status').textContent = 'Saved responses restored';
    else $('save-status').textContent = 'Responses save in this browser';
  } catch {
    storageBlocked = true;
    storageMessage = 'Browser saving is unavailable or saved data could not be read. Existing storage has been preserved. Export JSON to keep your work.';
    $('save-status').textContent = 'Browser saving unavailable — export a backup';
    document.body.classList.add('storage-error');
  }
}
 
function persist() {
  if (!session) return false;
  if (storageBlocked) { notice(storageMessage); return false; }
  try {
    localStorage.setItem(storageKey(), JSON.stringify({
      schema_version: 1,
      rater_id: raterId(),
      responses: [...responses].map(([id, response]) => ({id, response}))
    }));
    $('save-status').textContent = 'All changes saved in this browser';
    document.body.classList.remove('storage-error');
    return true;
  } catch {
    $('save-status').textContent = 'Not saved — export a JSON backup';
    document.body.classList.add('storage-error');
    notice('Browser storage is full or unavailable. Your current responses remain in this tab. Export JSON before closing it.');
    return false;
  }
}
 
function buildScales() {
  for (const [key, {labels}] of Object.entries(RATINGS)) {
    // Shown beside the buttons until a rating is hovered or chosen.
    $(key).dataset.ends = `1 = ${labels[0]}\n${labels.length} = ${labels.at(-1)}`;
    $(key).replaceChildren(...labels.map((text, i) => {
      const label = document.createElement('label');
      const input = document.createElement('input');
      input.type = 'radio'; input.name = key; input.value = String(i + 1);
      input.addEventListener('change', saveForm);
      const number = document.createElement('span'); number.className = 'scale-number'; number.textContent = i + 1;
      const caption = document.createElement('span'); caption.className = 'scale-label'; caption.textContent = text;
      label.append(input, number, caption);
      return label;
    }));
  }
}
 
function buildTabs() {
  $('clip-tabs').replaceChildren();
  clips.forEach((clip, i) => {
    const button = document.createElement('button');
    button.id = 'clip-tab-' + i; button.type = 'button'; button.role = 'tab';
    button.setAttribute('aria-controls', 'clip-panel');
    const dot = document.createElement('span'); dot.className = 'tab-dot'; dot.setAttribute('aria-hidden', 'true');
    const title = document.createElement('span'); title.className = 'tab-title'; title.textContent = clip.title || clip.filename || 'Clip ' + (i + 1);
    button.append(dot, title); button.title = clip.title;
    button.addEventListener('click', () => selectClip(i));
    button.addEventListener('keydown', event => {
      let target;
      if (event.key === 'ArrowRight') target = (i + 1) % clips.length;
      if (event.key === 'ArrowLeft') target = (i - 1 + clips.length) % clips.length;
      if (event.key === 'Home') target = 0;
      if (event.key === 'End') target = clips.length - 1;
      if (target !== undefined) { event.preventDefault(); selectClip(target, true); }
    });
    $('clip-tabs').append(button);
  });
}
 
function updateProgress() {
  const total = clips.length;
  const count = clips.filter(clip => responseFor(clip.id).completed).length;
  $('progress-text').textContent = `${count} of ${total} clips complete`;
  const percent = total ? Math.round(count / total * 100) : 0;
  $('progress-percent').textContent = percent + '%';
  $('progress').max = total || 1; $('progress').value = count;
  $('progress').textContent = percent + '%';
  clips.forEach((clip, i) => {
    const button = $('clip-tab-' + i), saved = responseFor(clip.id);
    if (!button) return;
    button.setAttribute('aria-selected', String(i === index)); button.tabIndex = i === index ? 0 : -1;
    button.classList.toggle('tab-complete', saved.completed);
    button.querySelector('.tab-dot').textContent = saved.completed ? '✓' : (i + 1);
    button.setAttribute('aria-label', `${clip.title || clip.filename}, ${saved.completed ? 'complete' : 'incomplete'}`);
  });
  if (!current()) return;
  const saved = responseFor();
  $('clip-state').textContent = saved.completed ? 'Complete' : hasStarted(saved) ? 'In progress' : 'Not started';
  $('clip-state').classList.toggle('complete', saved.completed);
  const left = missingRatings(saved).length;
  $('completion-help').textContent = left ? `${left} of ${RATING_KEYS.length} ratings left. Answers save automatically.` : 'All ratings given. This clip is complete, and you can still change your answers.';
}
 
function saveForm() {
  if (!current()) return;
  const saved = responseFor();
  for (const key of RATING_KEYS) saved[key] = Number($(key).querySelector('input:checked')?.value) || null;
  saved.usefulness_comment = $('usefulness_comment').value;
  const wasComplete = saved.completed;
  saved.completed = !missingRatings(saved).length; saved.updated_at = new Date().toISOString();
  responses.set(current().id, saved);
  const stored = persist(); updateProgress();
  if (stored && !wasComplete && clips.every(clip => responseFor(clip.id).completed)) {
    notice('All clips are complete. Export your responses from “Survey responses” above.');
  }
}
 
function showVideoMessage(title, text) {
  $('video-message-title').textContent = title;
  $('video-message-text').textContent = text;
  $('video-message').hidden = false;
}
 
function selectClip(target, focus = false) {
  if (target < 0 || target >= clips.length) return;
  video.pause(); index = target;
  const clip = current(), saved = responseFor();
  $('clip-panel').hidden = false;
  $('clip-panel').setAttribute('aria-labelledby', 'clip-tab-' + index);
  $('clip-title').textContent = clip.title || clip.filename;
  $('transcript').textContent = clip.transcript;
  for (const key of ['gesture_meaning', 'communicative_intent', 'reasoning']) $(key).textContent = clip.prediction[key];
  // Optional: clips without a movement description simply don't show that row.
  $('gesture_movement').textContent = clip.prediction.gesture_movement || '';
  $('gesture_movement_row').hidden = !clip.prediction.gesture_movement;
  for (const key of RATING_KEYS) for (const input of $(key).querySelectorAll('input')) input.checked = Number(input.value) === saved[key];
  $('usefulness_comment').value = saved.usefulness_comment;
  $('video-message').hidden = true;
  video.removeAttribute('src');
  if (clip.src) { video.src = clip.src; $('replay').disabled = false; }
  else { showVideoMessage('Video unavailable', 'This clip has no playable video source.'); $('replay').disabled = true; }
  video.load(); video.playbackRate = Number($('playback-speed').value);
  $('clip-position').textContent = `Clip ${index + 1} of ${clips.length}`;
  $('bottom-position').textContent = `${index + 1} / ${clips.length}`;
  $('previous').disabled = index === 0; $('next').disabled = index === clips.length - 1;
  updateProgress();
  const tab = $('clip-tab-' + index);
  if (focus) tab.focus();
  const tabs = $('clip-tabs');
  if (tab.offsetLeft < tabs.scrollLeft || tab.offsetLeft + tab.offsetWidth > tabs.scrollLeft + tabs.clientWidth) tabs.scrollLeft = tab.offsetLeft - tabs.offsetLeft;
}
 
function setClips(next) { clips = next; index = 0; buildTabs(); if (clips.length) selectClip(0); else { $('clip-panel').hidden = true; updateProgress(); } }
 
function normalizeManifest(manifest) {
  if (!Array.isArray(manifest.clips)) throw new Error('data/clips.json must contain a clips array.');
  const ids = new Set();
  return manifest.clips.map((clip, i) => {
    if (!clip || typeof clip.id !== 'string' || !clip.id || ids.has(clip.id)) throw new Error('Each clip needs a unique nonempty string id.');
    if (!clip.prediction || !clip.transcript) throw new Error(`Clip ${clip.id} has no model response or transcript.`);
    ids.add(clip.id);
    let src = '';
    if (typeof clip.src === 'string' && clip.src) {
      const url = new URL(clip.src, document.baseURI);
      if (!['http:', 'https:'].includes(url.protocol)) throw new Error('Video sources must use relative paths or HTTP(S) URLs.');
      if (location.protocol === 'https:' && url.protocol === 'http:') throw new Error('Use HTTPS video URLs on an HTTPS site.');
      src = clip.src;
    }
    return {...clip, src, title: typeof clip.title === 'string' ? clip.title : `Clip ${i + 1}`, filename: typeof clip.filename === 'string' ? clip.filename : clip.id};
  });
}
 
function exportPayload() {
  return {app: APP, schema_version: 1, rater_id: raterId(), exported_at: new Date().toISOString(), responses: clips.map(clip => ({clip, response: responseFor(clip.id)}))};
}
 
function download(content, extension, mime) {
  if (!clips.length) { notice('Load a clip set before exporting.'); return; }
  const blobURL = URL.createObjectURL(new Blob([content], {type: mime}));
  const anchor = document.createElement('a');
  const rater = raterId().replace(/[^a-zA-Z0-9_-]+/g, '_') || 'rater';
  anchor.href = blobURL; anchor.download = `survey-responses_${rater}_${new Date().toISOString().replaceAll(':', '-').slice(0, 19)}.${extension}`;
  document.body.append(anchor); anchor.click(); anchor.remove();
  setTimeout(() => URL.revokeObjectURL(blobURL), 1000);
  document.querySelector('.export-menu').open = false;
  notice('Export downloaded. Keep the JSON file as a backup; send the CSV or JSON file to the study coordinator.');
}
 
async function loadClips() {
  try {
    const response = await fetch('data/clips.json', {cache: 'no-store'});
    if (!response.ok) throw new Error(`Clip list returned HTTP ${response.status}.`);
    const manifest = await response.json();
    setClips(normalizeManifest(manifest));
    if (!clips.length) notice('No clips are configured in data/clips.json.');
    else if (clips.every(clip => !clip.src)) notice('Clips are listed, but none have a playable video source yet.');
    if (storageBlocked) notice(storageMessage);
  } catch (error) {
    notice('Could not load the clip list: ' + error.message + ' Run this site through an HTTP server, rather than opening index.html directly.');
  }
}
 
function bindWorkspace() {
  if (workspaceReady) return;
  workspaceReady = true;
  buildScales();
  $('usefulness_comment').addEventListener('input', saveForm);
  video.addEventListener('contextmenu', event => event.preventDefault());
  $('import-button').addEventListener('click', () => $('import-json').click());
  $('previous').addEventListener('click', () => selectClip(index - 1));
  $('next').addEventListener('click', () => selectClip(index + 1));
  $('playback-speed').addEventListener('change', () => { video.playbackRate = Number($('playback-speed').value); });
  $('replay').addEventListener('click', () => { video.currentTime = 0; video.play().catch(() => notice('Playback could not start. Try the video controls or check that the file is supported.')); });
  video.addEventListener('error', () => {
    if (current()?.src) showVideoMessage('This video could not be loaded', 'Check that the clip is available and uses a browser-supported MP4 codec.');
  });
  video.addEventListener('loadedmetadata', () => { $('video-message').hidden = true; video.playbackRate = Number($('playback-speed').value); });
  // Answers save as they are given; pressing Enter must not reload the page.
  $('survey-form').addEventListener('submit', event => event.preventDefault());
 
  $('export-json').addEventListener('click', () => download(JSON.stringify(exportPayload(), null, 2), 'json', 'application/json'));
  $('export-csv').addEventListener('click', () => { const payload = exportPayload(); download(toCSV(payload.responses, payload.rater_id), 'csv', 'text/csv;charset=utf-8'); });
  $('import-json').addEventListener('change', async event => {
    const file = event.target.files[0]; if (!file) return;
    try {
      const parsed = parseImport(JSON.parse(await file.text()), clips.map(clip => clip.id));
      const hasExisting = [...parsed.records.keys()].some(id => { return hasStarted(responseFor(id)); });
      if (hasExisting && !confirm('Importing will replace responses for matching clips in this browser. Export a backup first if you want to keep them. Continue?')) return;
      for (const [id, value] of parsed.records) responses.set(id, value);
      const stored = persist(); selectClip(index);
      notice(`Imported ${parsed.records.size} matching clip responses.${parsed.ignored ? ` Ignored ${parsed.ignored} records from other clip sets.` : ''}${stored ? '' : ' Browser saving is unavailable; export JSON before closing this tab.'}`);
    } catch (error) { notice('Import failed: ' + error.message); }
    finally { event.target.value = ''; }
  });
  window.addEventListener('storage', event => {
    if (!session) return;
    if (event.key === storageKey()) {
      storageBlocked = true;
      storageMessage = 'Responses changed in another tab. Export a JSON backup from this tab, then reload to use the other tab’s saved responses. Browser saving is paused to avoid overwriting them.';
      $('save-status').textContent = 'Changed in another tab — export and reload';
      document.body.classList.add('storage-error');
      notice(storageMessage);
    }
  });
  $('sign-out').addEventListener('click', () => {
    if (responses.size && !confirm('Sign out? Your responses remain saved for this email on this device. Export a backup if you need a portable copy.')) return;
    signOut();
    session = null;
    clips = [];
    responses = new Map();
    notice('');
    showAuthScreen();
  });
}
 
async function enterWorkspace(nextSession) {
  session = nextSession;
  bindWorkspace();
  restore();
  showWorkspace();
  await loadClips();
}
 
$('auth-tab-create').addEventListener('click', () => setAuthMode('create'));
$('auth-tab-signin').addEventListener('click', () => setAuthMode('signin'));
$('auth-form').addEventListener('submit', async event => {
  event.preventDefault();
  showAuthError('');
  const email = $('auth-email').value;
  const password = $('auth-password').value;
  const confirm = $('auth-password-confirm').value;
  if (!isValidEmail(email)) { showAuthError('Enter a valid email address.'); $('auth-email').focus(); return; }
  if (authMode === 'create') {
    if (!isValidPassword(password)) { showAuthError('Password must be 8–128 characters.'); $('auth-password').focus(); return; }
    if (password !== confirm) { showAuthError('Passwords do not match.'); $('auth-password-confirm').focus(); return; }
  } else if (!password) {
    showAuthError('Enter your password.');
    $('auth-password').focus();
    return;
  }
  $('auth-submit').disabled = true;
  try {
    const next = authMode === 'create' ? await createAccount(email, password) : await signIn(email, password);
    $('auth-form').reset();
    await enterWorkspace(next);
  } catch (error) {
    showAuthError(error.message || 'Could not complete sign-in.');
  } finally {
    $('auth-submit').disabled = false;
  }
});
 
const existing = getSession();
if (existing) {
  $('auth-screen').hidden = true;
  enterWorkspace(existing);
} else {
  showAuthScreen();
}
 