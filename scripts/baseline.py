"""Score an untrained (or trained) Qwen model on a test set. Meant for the GPU machine.

Usage: python scripts/baseline.py Qwen/Qwen3.5-4B data/sets/real_test [--adapter path] [--limit 20]
Needs: pip install torch transformers accelerate opencv-python-headless (and peft for --adapter)
"""
import argparse
import json
from pathlib import Path

import numpy as np

from zookeepers.camera_fx import read_video
from zookeepers.dataset import grade

ap = argparse.ArgumentParser()
ap.add_argument("model")
ap.add_argument("data")
ap.add_argument("--adapter")
ap.add_argument("--limit", type=int)
ap.add_argument("--fps", type=float, default=4, help="frame rate of the example videos")
a = ap.parse_args()

import torch
from transformers import AutoModelForImageTextToText, AutoProcessor

proc = AutoProcessor.from_pretrained(a.model)
model = AutoModelForImageTextToText.from_pretrained(a.model, dtype="auto" if torch.cuda.is_available() else torch.float32, device_map="auto")
if a.adapter:
    from peft import PeftModel
    model = PeftModel.from_pretrained(model, a.adapter)
START = '{"behavior": "'  # begins every answer, so an untrained model is scored on what it sees and not on its formatting
root = Path(a.data)
ex = [json.loads(line) for line in open(root / "examples.jsonl")]
if a.limit and a.limit < len(ex):  # spread over the whole set
    ex = [ex[i * len(ex) // a.limit] for i in range(a.limit)]
answers = []
for i, e in enumerate(ex):
    frames = np.stack(read_video(root / e["messages"][0]["content"][0]["video"]))[..., ::-1].copy()
    # Frames are decoded here and passed in directly, so no extra video library is needed.
    text = proc.apply_chat_template(e["messages"][:1], add_generation_prompt=True, tokenize=False, enable_thinking=False) + START
    about = {"fps": a.fps, "total_num_frames": len(frames), "duration": len(frames) / a.fps, "frames_indices": list(range(len(frames)))}
    x = proc(text=[text], videos=[frames], videos_kwargs={"do_sample_frames": False, "video_metadata": [about]}, return_tensors="pt").to(model.device)
    with torch.inference_mode():
        y = model.generate(**x, max_new_tokens=160, do_sample=False)
    answers.append(START + proc.batch_decode(y[:, x["input_ids"].shape[1]:], skip_special_tokens=True)[0])
    print(i + 1, "/", len(ex), e["meta"].get("source_label") or e["meta"]["accept"][0], "->", answers[-1][:110].replace("\n", " "), flush=True)
result = grade(ex, answers)
name = (a.adapter or a.model).replace("/", "_")
(root / f"result_{name}.json").write_text(json.dumps({"result": result, "answers": answers}, indent=1))
print(json.dumps(result, indent=1))
