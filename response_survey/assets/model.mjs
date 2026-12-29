export const APP = 'Response Survey';
const ACCURACY = ['Completely incorrect', 'Mostly incorrect', 'Partly correct', 'Mostly correct', 'Fully correct'];
const SUPPORT = ['Not supported at all', 'Slightly supported', 'Partly supported', 'Mostly supported', 'Fully supported'];
const ADDED = ['Nothing new', 'A little', 'Some', 'Quite a lot', 'A great deal'];
const USEFULNESS = ['Not at all useful', 'Slightly useful', 'Moderately useful', 'Very useful', 'Extremely useful'];
// Labels are listed from 1 to 5.
export const RATINGS = {
  meaning_rating: {name: 'Gesture meaning', labels: ACCURACY},
  intent_rating: {name: 'Communicative intent', labels: ACCURACY},
  reasoning_rating: {name: 'Reasoning', labels: SUPPORT},
  added_information_rating: {name: 'Added information', labels: ADDED},
  usefulness_rating: {name: 'Usefulness', labels: USEFULNESS}
};
export const RATING_KEYS = Object.keys(RATINGS);
const PREDICTIONS = ['gesture_meaning', 'communicative_intent', 'reasoning'];

export function emptyResponse() {
  return {...Object.fromEntries(RATING_KEYS.map(key => [key, null])), usefulness_comment: '', completed: false, updated_at: null};
}
export function missingRatings(response) {
  return RATING_KEYS.filter(key => !(Number.isInteger(response?.[key]) && response[key] >= 1 && response[key] <= 5));
}
export function hasStarted(response) {
  return RATING_KEYS.some(key => response[key] !== null) || response.usefulness_comment.trim().length > 0;
}
export function cleanResponse(raw) {
  const result = emptyResponse();
  if (!raw || typeof raw !== 'object') return result;
  const invalid = missingRatings(raw);
  for (const key of RATING_KEYS) if (!invalid.includes(key)) result[key] = raw[key];
  result.usefulness_comment = typeof raw.usefulness_comment === 'string' ? raw.usefulness_comment : '';
  // A clip is complete as soon as every rating is given.
  result.completed = !invalid.length;
  result.updated_at = typeof raw.updated_at === 'string' ? raw.updated_at : null;
  return result;
}
export function csvCell(value) {
  let text = String(value ?? '');
  // Prevent spreadsheet software interpreting user-provided text as formulas.
  if (/^[\s]*[=+@-]/.test(text)) text = "'" + text;
  return '"' + text.replaceAll('"', '""') + '"';
}
export function toCSV(records, rater) {
  const headers = ['rater_id', 'clip_id', 'filename', 'gesture_index', 'transcript', ...PREDICTIONS.map(key => 'predicted_' + key), ...RATING_KEYS, 'usefulness_comment', 'completed', 'updated_at'];
  const rows = records.map(({clip, response}) => [rater, clip.id, clip.filename, clip.gesture_index, clip.transcript, ...PREDICTIONS.map(key => clip.prediction[key]), ...RATING_KEYS.map(key => response[key]), response.usefulness_comment, response.completed, response.updated_at]);
  return '\uFEFF' + [headers, ...rows].map(row => row.map(csvCell).join(',')).join('\r\n');
}
export function parseImport(payload, clipIds) {
  if (payload?.app !== APP || payload.schema_version !== 1 || !Array.isArray(payload.responses)) throw new Error('Choose a JSON backup exported by Response Survey (schema version 1).');
  const validIds = new Set(clipIds), records = new Map();
  let ignored = 0;
  for (const record of payload.responses) {
    if (typeof record?.clip?.id !== 'string' || !validIds.has(record.clip.id)) { ignored++; continue; }
    if (!record.response || typeof record.response !== 'object') throw new Error('The backup contains an invalid response. Nothing was imported.');
    if (records.has(record.clip.id)) throw new Error('The backup contains duplicate clip IDs. Nothing was imported.');
    records.set(record.clip.id, cleanResponse(record.response));
  }
  if (!records.size) throw new Error('No clips in this backup match the clips and model responses currently loaded.');
  return {records, ignored};
}
