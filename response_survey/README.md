# Response Survey

A website where speech-language pathologists (SLPs) rate the model's gesture analysis. It uses the same layout as `../intent-annotator`: video and transcript on the left, questions on the right.

## Run it

```bash
python3 scripts/prepare_survey.py                       # builds data/clips.json, copies videos
python3 -m http.server 8010 --bind 127.0.0.1
```

Open http://localhost:8010 (forward the port with SSH if the server is remote). Do not open `index.html` directly.

## What SLPs rate

| Section | Rating | Scale, 1 to 5 |
| --- | --- | --- |
| 01 Model Response Quality Assessment | Gesture meaning | Completely incorrect, Mostly incorrect, Partly correct, Mostly correct, Fully correct |
| | Communicative intent | same as above |
| | Reasoning for intent | Not supported at all, Slightly, Partly, Mostly, Fully supported |
| 02 Added information | Whole analysis | Nothing new, A little, Some, Quite a lot, A great deal |
| 03 Usefulness, with an optional comment | Whole analysis | Not at all, Slightly, Moderately, Very, Extremely useful |

A clip is complete as soon as all five ratings are given.

The question wording is in `index.html`; the scale labels are in `assets/model.mjs`.

## Collecting answers

Answers save in the SLP's own browser. **Nothing is sent to a server.** Each SLP must choose **Survey responses → Export CSV** and send you the file. The JSON export is a backup that can be imported again.

The CSV has one row per clip: rater, clip, transcript, the three model texts, the five ratings (1–5), the comment, `completed` and `updated_at`. Clips not finished have `completed` = `false`.

## Where the data comes from

`scripts/prepare_survey.py` joins three sources by video name and gesture number:

- **Model responses:** `ckpts/runs/hierarchical_pose_qwen3/final_val_set_responses.json`. Each prediction appears once per reference answer there; repeats are merged.
- **Transcripts:** `../intent-annotator/data/clips.json`.
- **Videos:** `neural2/control/annotations/intent/video_clips`.

The model's gesture movement description is also shown when the response file has one.

Clips are ordered from highest to lowest agreement with the SLP reference answers: the mean ROUGE-1 F1 over all references and the gesture meaning, intent and reasoning texts. The script prints the scores.

Reference answers and agreement scores are never copied into the site. Use `--responses`, `--transcripts` or `--videos` for other files. A clip's ID changes when the model's text changes, so old ratings never attach to new text; export answers before switching.

## Privacy

The sign-in only separates raters in one browser. **It does not protect the videos or transcripts:** anyone who can reach the site's address can fetch them. The video's download button is hidden, but that does not prevent saving. Before sharing the site beyond this machine, put it behind real access control, such as your university's login.

## Tests

```bash
node --test tests/*.test.mjs
python3 -m unittest discover -s tests
```
