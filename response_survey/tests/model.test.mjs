import test from 'node:test';
import assert from 'node:assert/strict';
import {RATINGS, emptyResponse, missingRatings, cleanResponse, toCSV, parseImport} from '../assets/model.mjs';

const filled = {meaning_rating: 4, intent_rating: 1, reasoning_rating: 2, added_information_rating: 3, usefulness_rating: 5, usefulness_comment: '', completed: true, updated_at: 'now'};
const clip = {id: 'a.mp4#1', filename: 'a.mp4', gesture_index: 1, transcript: 'One\nTwo, "quoted"', prediction: {gesture_meaning: 'M', communicative_intent: 'I', reasoning: 'R'}};

test('every point on every scale has a label', () => {
  for (const {labels} of Object.values(RATINGS)) assert.equal(new Set(labels).size, 5);
});
test('all five ratings are required and the comment is optional', () => {
  assert.equal(missingRatings(emptyResponse()).length, 5);
  assert.deepEqual(missingRatings(filled), []);
  // Answers saved with the earlier three-question version stay incomplete until the new ratings are given.
  const {reasoning_rating, added_information_rating, ...old} = filled;
  assert.equal(cleanResponse(old).completed, false);
  assert.equal(cleanResponse(old).meaning_rating, 4);
  for (const bad of [0, 6, 2.5, '3', null]) assert.equal(cleanResponse({...filled, intent_rating: bad}).completed, false);
});
test('import matches clip IDs and rejects duplicates', () => {
  const payload = {app: 'Response Survey', schema_version: 1, responses: [{clip, response: filled}, {clip: {id: 'a.mp4#2'}, response: filled}]};
  const parsed = parseImport(payload, ['a.mp4#1']);
  assert.equal(parsed.ignored, 1);
  assert.deepEqual(parsed.records.get('a.mp4#1'), filled);
  assert.throws(() => parseImport(payload, ['a.mp4#3']), /No clips/);
  assert.throws(() => parseImport({...payload, responses: [payload.responses[0], payload.responses[0]]}, ['a.mp4#1']), /duplicate/);
});
test('CSV keeps ratings and multiline text, and neutralizes formulas', () => {
  const csv = toCSV([{clip, response: {...filled, usefulness_comment: '=1+1'}}], 'slp@x.edu');
  assert.ok(csv.startsWith('\uFEFF"rater_id"'));
  assert.ok(csv.includes('"M","I","R","4","1","2","3","5","\'=1+1","true","now"'));
  assert.ok(csv.includes('One\nTwo, ""quoted""'));
});
