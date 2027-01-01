# Zookeepers.AI

Watch zoo chimps from a fixed camera, log what each one does with a short note, and tell the keeper when something changes.

A small vision model (Qwen) watches the video and writes one record per chimp per minute: time, behavior, details, note.
The daily check compares each chimp with its own past three weeks. A larger model turns what it finds into plain words and answers the keeper's questions.
Filming and labeling real chimps is slow, so the small model learns mostly from a 3D zoo built here, and is tested on real footage.

This is a proof of concept. It flags changes for a keeper to look at. It does not diagnose, and no keeper or vet has reviewed the behavior list yet.

## What is here

| Part | Where |
| --- | --- |
| Behavior list, record format and the small model's prompt | `zookeepers/spec.py` |
| Simulated daily life with planted problems | `zookeepers/life.py` |
| Database, daily check, alerts, questions, web app | `db.py`, `check.py`, `alerts.py`, `ask.py`, `server.py`, `app.html` |
| 3D chimps, 14 animations, a yard and an indoor room | `zookeepers/zoo/` |
| Zoo-camera look: low resolution, blur, noise, compression, lens bend, night mode | `zookeepers/camera_fx.py` |
| Training examples, real test set and scoring | `dataset.py`, `real_data.py`, `scripts/baseline.py` |

## Try the keeper app

```
pip install -e ".[dev]"
python scripts/make_demo.py
uvicorn zookeepers.server:app
```

Open http://localhost:8000. The demo holds 60 simulated days for six chimps. No model is needed: questions then get a simpler built-in answer.
To use one, set `ZK_LLM_URL` (an OpenAI-style address ending in `/v1`), `ZK_LLM_MODEL` and, if needed, `ZK_LLM_KEY`. Ollama and vLLM both work this way.

## Make training video

```
pip install -e ".[render]"
python -m zookeepers.zoo.render out/train --count 2000 --looks 3 --gpu
python -m zookeepers.zoo.render out/test --split test --count 100 --gpu
```

Every clip is planned around one behavior, and rare behaviors come up as often as common ones. Add `--must grooming` to ask for one.
`python scripts/preview.py preview.mp4 out/train/train_000000 ...` makes a labeled grid video to look over.

Each clip folder holds `clean.mp4`, one `camera.mp4` per camera look, and `labels.json` with boxes, behaviors and notes for every chimp.
An interrupted run continues where it stopped. Test clips use two cameras that training never sees.
Labels say what a careful person could tell from the degraded video. If a chimp is too small, blurred or hidden, the label says so, even when the scene knows better.

## Real footage

```
python -m zookeepers.real_data data/real/panaf500
python -m zookeepers.dataset real data/real/panaf500 data/sets
python -m zookeepers.dataset synthetic out/train data/sets/train
```

[PanAf500](https://data.bris.ac.uk/data/dataset/1h73erszj3ckn2qjwm4sqmr2wt) is wild camera-trap video of chimps and gorillas. It is for non-commercial use, so it stays out of this repository (`data/` is ignored).
It covers sitting, standing, walking, running, climbing and hanging only. Eating, grooming, rocking and the rest have no real test yet.

## On the training machine

1. Install the packages above, plus `torch transformers accelerate peft`.
2. Render a small batch with `--gpu` first and look at it. GPU rendering has not been tested yet.
3. Score the untrained model: `python scripts/baseline.py Qwen/Qwen3.5-4B data/sets/real_test`.
4. Train with LoRA on `data/sets/train` and `data/sets/real_train` (Qwen chat format).
5. Score again with `--adapter path`.

## Checks

`pytest` runs the tests. `python scripts/eval_check.py 100 12` measures how many planted problems the daily check catches.
