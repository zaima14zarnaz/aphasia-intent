# Aphasia Gesture Intent

This project finds meaningful gestures in conversational video and infers what the speaker is trying to communicate. It combines body and hand movement with the aligned speech transcript, and it is aimed at supporting speech-language pathologists (SLPs) who work with people with aphasia.

It works in two stages:

1. **Meaningful gesture detection** classifies a video segment as a meaningful gesture or not.
2. **Communicative intent inference** uses a large vision-language model (LVLM) to describe the gesture, interpret it, and infer the speaker's intent with a short reasoning.

## Model architecture

### Overall pipeline

![Two-stage pipeline: meaningful gesture detection followed by communicative intent inference](model_arch_fig.png)

**Detection.** A graph convolutional network (GCN) encodes pose landmarks and BERT encodes the transcript. Attention fuses the two, a bidirectional Mamba encoder models the frame sequence, and a classifier makes the decision.

**Intent inference.** Four prompts run in sequence, each returning JSON:

| Prompt | Input | Output |
| --- | --- | --- |
| A1 | Transcript | Conversation topic |
| A2 | Gesture (RGB frames or motion tokens) | Gesture movement description |
| B | A1 and A2 outputs | Gesture meaning |
| C | Gesture meaning, conversation topic, transcript | Communicative intent and reasoning |

The figure shows Qwen2.5-VL-7B-Instruct, the default model. The training code also accepts Qwen3-VL-8B, Gemma 4 12B, InternVL3-8B, InstructBLIP-7B and LLaVA-1.5-7B.

### Token-efficient pose representation

![Part-wise motion encoding, cross-part interaction, and LoRA adaptation of the language model](token_efficient_pose_representation.png)

In the pose variant, Prompt A2 receives compact motion tokens instead of RGB frames:

- **Part-wise encoding:** OpenPose body and hand landmarks (67 joints) are split into seven parts: left and right hand, fingers and palm, plus the head. Temporal Transformers encode each part's movement.
- **Cross-part interaction:** a Transformer lets the parts attend to each other at matching times.
- **Projection:** a learned projector maps the result to the LVLM's embedding size. With the default 8 selected time steps, a gesture takes 7 × 8 = 56 motion tokens.
- **Training:** the motion modules and LoRA adapters are trained; the base LVLM stays frozen. The caption loss compares generated descriptions with those written by SLPs.

## Sample prediction

Clip [`90-1_6_EN.mp4`](response_survey/videos/90-1_6_EN.mp4) is from the validation set. The prediction is from **Qwen3-VL-8B with the hierarchical pose pipeline**, taken from that run's `final_val_set_responses.json`.

**Transcript**

> Participant: other hand side the bread .\
> Participant: spread [gesture] spread the peanut butter .

**Model response**

| Prompt | Field | Prediction |
| --- | --- | --- |
| A1 | Conversation topic | How to make a peanut butter sandwich |
| A2 | Gesture movement description | Participant uses his hand in a spreading motion. |
| B | Gesture meaning | The gesture likely depicts spreading something onto something else. |
| C | Communicative intent | The participant is trying to communicate the spreading of peanut butter onto bread. |
| C | Reasoning | The gesture helps to convey the spreading of peanut butter onto bread. |

**One of the three reference annotations for this clip**

| Field | Reference |
| --- | --- |
| Gesture movement description | With the palm in a downward facing position, the participant moves the left arm back and forth. |
| Gesture meaning | The palm moving back and forth in the downward position is meant to depict the spreading of peanut butter. |
| Communicative intent | The participant is describing spreading peanut butter onto something. The transcript mention "bread" and "spread the peanut butter", indicating that they are trying to describe spreading the peanut butter on a piece of bread. |
| Reasoning | The hand movement paired with the spoken words, "spread the peanut butter" indicates that the participant is trying to support the description of spreading the peanut butter. |

## Results

![Validation scores for communicative intent, reasoning and gesture description across prompting and training strategies](aphasia_results.png)

These scores are for **Qwen2.5-VL-7B**. Higher is better for every metric.

| Supervised strategy | Intent ROUGE-1 | Intent BLEU | Reasoning ROUGE-1 | Reasoning BLEU | Description ROUGE-1 | Description BLEU |
| --- | --- | --- | --- | --- | --- | --- |
| Single prompt | 0.551 | 37.232 | 0.344 | 3.420 | – | – |
| Hierarchical, RGB | 0.622 | 44.014 | **0.393** | **16.514** | 0.388 | 10.977 |
| Hierarchical, pose | **0.637** | **44.636** | 0.386 | 7.558 | **0.429** | **13.660** |

- **Supervised training improves intent inference** over zero-shot prompting on every metric shown.
- **Pose tokens give the best gesture descriptions** on every metric shown.
- **Pose and RGB are close on intent.** RGB is stronger on most reasoning metrics.

The validation set is small: 10 gestures from one video, each with three reference annotations. Training used 20 gestures from three other videos. Treat small differences between strategies as preliminary. ROUGE, METEOR and BERTScore use the best-matching reference for each gesture. BLEU is a sentence-level mean for zero-shot intent and reasoning but a corpus score for supervised runs, so those two are not directly comparable.

## Repository layout

| Path | Contents |
| --- | --- |
| [`src/pre_process/`](src/pre_process/) | Transcript and annotation readers, gesture segment extraction, landmark storage |
| [`src/model/`](src/model/) | Gesture detection models and pose extractors |
| [`src/train.py`](src/train.py) | Gesture detection training |
| [`src/intent_generation/`](src/intent_generation/) | Intent inference: models, prompts, training, metrics and result plots |
| [`intent-annotator/`](intent-annotator/README.md) | Website where SLPs annotate gestures and intent |
| [`response_survey/`](response_survey/README.md) | Website where SLPs rate model responses |

## Training

The video, transcript and annotation data and the trained weights are not included. Default data paths in the scripts point to the original server, so pass your own with the options below or edit the constants at the top of each script.

Intent inference needs PyTorch, `transformers`, `peft` and `accelerate`. Install the metric packages and run training from `src/intent_generation`:

```bash
cd src/intent_generation
pip install -r requirements-metrics.txt

# Hierarchical prompts with pose motion tokens
python train.py \
    --epochs 50 \
    --gpu 0 \
    --lvlm-model qwen3-vl-8b \
    --model-file model/p_A1_A2_B_C_pose.py \
    --prompts-file prompts/A1_A2_B_C_pose.json \
    --dataset-dir /path/to/annotations \
    --rgb-dir /path/to/gest_segments \
    --landmarks-dir /path/to/openpose_landmarks \
    --bleurt-checkpoint /path/to/BLEURT-20 \
    --output-dir runs/hierarchical_pose
```

Use `train_rgb.py` for the other variants:

| Variant | `--model-file` | `--prompts-file` |
| --- | --- | --- |
| Hierarchical prompts with RGB frames | `model/p_A1_A2_B_C_rgb.py` | `prompts/A1_A2_B_C_rgb.json` |
| Single prompt | `model/pC.py` | `prompts/C.json` |

More example commands, including the result comparison script, are in [`run_cmnds.txt`](src/intent_generation/run_cmnds.txt).
