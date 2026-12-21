"""Real-time emotion detection (small front end + live client).

Run:  python app.py
Put the trained model files in ./model  (or set MODEL_DIR).
"""
import os
import time
from pathlib import Path

import gradio as gr
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

MODEL_DIR = Path(os.getenv("MODEL_DIR", Path(__file__).parent / "model"))
MAX_LENGTH = 128  # same value used in training
EMOJI = {"sadness": "😢", "joy": "😄", "love": "❤️",
         "anger": "😠", "fear": "😨", "surprise": "😲"}

if not (MODEL_DIR / "config.json").exists():
    raise SystemExit(f"config.json not found in {MODEL_DIR}. Copy the trained model files there.")

# The model and tokenizer are loaded once at startup
tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR).eval()


def predict(text):
    if not text or not text.strip():
        return {}, ""
    start = time.perf_counter()
    inputs = tokenizer(text, truncation=True, max_length=MAX_LENGTH, return_tensors="pt")
    with torch.no_grad():
        probs = model(**inputs).logits.softmax(dim=-1)[0]
    ms = (time.perf_counter() - start) * 1000
    scores = {}
    for i, p in enumerate(probs):
        name = model.config.id2label[i]
        scores[f"{EMOJI.get(name, '')} {name}"] = float(p)
    return scores, f"Response time: {ms:.0f} ms"


with gr.Blocks(title="Live emotion detector") as demo:
    gr.Markdown("# Live emotion detector\nType in English. The result updates as you type.")
    text = gr.Textbox(label="Your text", placeholder="i am so happy today", lines=3)
    result = gr.Label(label="Emotion and confidence", num_top_classes=6)
    speed = gr.Markdown()
    gr.Examples(["i am feeling grouchy", "i didnt feel humiliated",
                 "i feel so scared about tomorrow"], inputs=text)
    # "change" covers typing and clicking an example; only the latest text is processed
    text.change(predict, text, [result, speed], trigger_mode="always_last", show_progress="hidden")

if __name__ == "__main__":
    demo.launch()
