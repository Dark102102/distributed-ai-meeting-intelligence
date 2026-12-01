# Benchmark summary

## Speech recognition

Meetings: m01_sprint_planning, m01_sprint_planning_snr10, m02_standup, m03_website_sync

| ASR model | WER | CPU seconds per audio minute |
|---|---|---|
| openai/whisper-base.en | 3.2% | 7.6 |
| openai/whisper-small.en | 2.9% | 17.8 |
| openai/whisper-tiny.en | 5.0% | 3.8 |

## Action and decision extraction

| Run | Model | Window | Precision | Recall | Owner acc. | Due acc. | Decision P/R | Suggestions as tasks | Ungrounded dropped | Extract s/meeting |
|---|---|---|---|---|---|---|---|---|---|---|
| whisper_base.en | Qwen/Qwen2.5-1.5B-Instruct | 120 | 0.67 | 0.69 | 0.71 | 0.79 | 0.50/0.45 | 3 | 1 | 71 |
| whisper_base.en | Qwen/Qwen2.5-1.5B-Instruct | 300 | 0.88 | 0.63 | 0.82 | 0.68 | 0.14/0.25 | 1 | 0 | 52 |
| whisper_base.en | Qwen/Qwen3-1.7B | 120 | 0.70 | 0.89 | 0.65 | 0.55 | 0.96/0.80 | 2 | 0 | 122 |
| reference | rules | 300 | 0.75 | 0.43 | 1.00 | 0.47 | 0.60/0.35 | 0 | 0 | 0 |
| whisper_base.en | rules | 300 | 0.67 | 0.17 | 1.00 | 0.33 | 0.20/0.05 | 0 | 0 | 0 |
| v1 prompt | rules | 300 | 0.67 | 0.17 | 1.00 | 0.33 | 0.20/0.05 | 0 | 0 | 0 |
| v1 prompt | Qwen/Qwen2.5-0.5B-Instruct | 300 | 0.00 | 0.00 | 0.00 | 0.00 | 0.06/0.25 | 0 | 0 | 13 |
| v1 prompt | Qwen/Qwen2.5-1.5B-Instruct | 300 | 0.89 | 0.46 | 0.62 | 0.56 | 0.20/0.20 | 1 | 0 | 29 |
