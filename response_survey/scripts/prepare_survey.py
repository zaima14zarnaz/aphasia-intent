#!/usr/bin/env python3
"""Build data/clips.json and copy the videos for the response survey.

Joins three sources by video name and gesture number (90-1.mp4 + gest_idx 1 -> 90-1_1_*.mp4):
  --responses    model predictions (final_val_set_responses.json)
  --transcripts  the intent annotator's data/clips.json (cleaned transcripts)
  --videos       the MP4 clips used by the intent annotator
Clips are ordered from highest to lowest agreement with the SLP reference answers: the
mean ROUGE-1 F1 over all references and the three texts shown to raters.
Reference answers and agreement scores are never copied into the site.
"""
import argparse
import hashlib
import json
import shutil
from statistics import fmean
from pathlib import Path
from urllib.parse import quote

ROOT = Path(__file__).resolve().parents[1]
DATA = Path('/data/quantization/zaima/aphasiabank')
DEFAULT_RESPONSES = DATA / 'ckpts/runs/hierarchical_pose_qwen3/final_val_set_responses.json'
DEFAULT_TRANSCRIPTS = ROOT.parent / 'intent-annotator/data/clips.json'
DEFAULT_VIDEOS = DATA / 'neural2/control/annotations/intent/video_clips'
FIELDS = {'gesture_meaning': 'gesture meaning', 'communicative_intent': 'communicative intent', 'reasoning': 'reasoning'}
# Shown to raters when the model produced it, but not required.
OPTIONAL_FIELDS = {'gesture_movement': 'gesture movement description'}
AGREEMENT_METRICS = ('gesture_meaning_rouge1_f1', 'intent_rouge1_f1', 'reasoning_rouge1_f1')


def load_predictions(path):
    """One prediction and agreement score per gesture; the file has one row per reference answer."""
    predictions, scores = {}, {}
    for row in json.loads(path.read_text(encoding='utf-8')):
        # The model's output file spells this key "fiename".
        video = row.get('filename') or row['fiename']
        key = (Path(video).stem, int(row['gest_idx']))
        prediction = {name: str(row['pred_response'].get(source) or '').strip() for name, source in FIELDS.items()}
        empty = [name for name, text in prediction.items() if not text]
        if empty:
            raise ValueError(f'Empty prediction for {key}: {", ".join(empty)}')
        for name, source in OPTIONAL_FIELDS.items():
            text = str(row['pred_response'].get(source) or '').strip()
            if text:
                prediction[name] = text
        if predictions.setdefault(key, prediction) != prediction:
            raise ValueError(f'Different predictions for the same gesture: {key}')
        values = [row['metrics'][name] for name in AGREEMENT_METRICS]
        if any(value is None for value in values):
            raise ValueError(f'Missing agreement score for {key}.')
        scores.setdefault(key, []).extend(values)
    return predictions, {key: fmean(values) for key, values in scores.items()}


def prepare(responses, transcripts, videos, root=ROOT):
    predictions, agreement = load_predictions(responses)
    if not predictions:
        raise ValueError('The response file contains no predictions.')
    order = sorted(predictions, key=lambda key: (-agreement[key], key))
    context = {}
    for clip in json.loads(transcripts.read_text(encoding='utf-8'))['clips']:
        video, gesture, _ = clip['filename'].rsplit('_', 2)
        context.setdefault((video, int(gesture)), []).append(clip)
    clips = []
    for number, key in enumerate(order, 1):
        matches = context.get(key, [])
        if len(matches) != 1:
            raise ValueError(f'Expected one transcript entry for {key}, found {len(matches)}.')
        source = matches[0]
        name, transcript = source['filename'], source.get('transcript', '').strip()
        if not transcript or source.get('placeholder_context', True):
            raise ValueError(f'No real transcript for {name}.')
        if not (videos / name).is_file():
            raise ValueError(f'Missing video: {videos / name}')
        # The ID changes with the prediction, so saved ratings never attach to different model text.
        digest = hashlib.sha256(json.dumps(predictions[key], sort_keys=True).encode()).hexdigest()[:8]
        clips.append({
            'id': f'{name}#{digest}', 'title': f'Clip {number:02d}', 'filename': name,
            'gesture_index': key[1], 'src': 'videos/' + quote(name),
            'transcript': transcript, 'prediction': predictions[key],
        })
    # Everything is checked before any file is written.
    (root / 'videos').mkdir(parents=True, exist_ok=True)
    (root / 'data').mkdir(parents=True, exist_ok=True)
    for clip in clips:
        shutil.copy2(videos / clip['filename'], root / 'videos' / clip['filename'])
    target = root / 'data/clips.json'
    temporary = target.with_suffix('.json.tmp')
    temporary.write_text(json.dumps({'schema_version': 1, 'clips': clips}, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    temporary.replace(target)
    for number, key in enumerate(order, 1):
        print(f'Clip {number:02d}  {key[0]} gesture {key[1]:<3} ROUGE-1 {agreement[key]:.3f}')
    return clips


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--responses', type=Path, default=DEFAULT_RESPONSES)
    parser.add_argument('--transcripts', type=Path, default=DEFAULT_TRANSCRIPTS)
    parser.add_argument('--videos', type=Path, default=DEFAULT_VIDEOS)
    args = parser.parse_args()
    try:
        clips = prepare(args.responses, args.transcripts, args.videos)
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.exit(1, f'Error: {error}\n')
    print(f'Prepared {len(clips)} clips in data/clips.json and videos/.')


if __name__ == '__main__':
    main()
