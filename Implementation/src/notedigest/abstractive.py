"""BART abstractive summarisation with long-document chunking."""
from __future__ import annotations
from functools import lru_cache
import os
from .preprocessing import chunk_text_by_words


@lru_cache(maxsize=1)
def load_bart(model_name: str = os.getenv("NOTEDIGEST_BART_MODEL", "facebook/bart-large-cnn")):
    """Load the pretrained BART model once. First run downloads model weights."""
    try:
        from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
    except ImportError as exc:
        raise RuntimeError("Install transformers and torch to use BART.") from exc
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
    return tokenizer, model


def bart_summary(text: str, target_sentences: int = 4,
                 model_name: str = os.getenv("NOTEDIGEST_BART_MODEL", "facebook/bart-large-cnn")) -> str:
    """Generate a fluent summary. Long inputs are summarised in overlapping chunks."""
    if not text.strip():
        return ""
    tokenizer, model = load_bart(model_name)
    import torch
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()
    chunk_summaries = []
    for chunk in chunk_text_by_words(text, max_words=650, overlap=50):
        inputs = tokenizer(chunk, return_tensors="pt", truncation=True, max_length=1024)
        inputs = {key: value.to(device) for key, value in inputs.items()}
        with torch.inference_mode():
            output = model.generate(**inputs, max_length=180, min_length=35,
                                    num_beams=4, length_penalty=1.8,
                                    no_repeat_ngram_size=3, early_stopping=True)
        chunk_summaries.append(tokenizer.decode(output[0], skip_special_tokens=True))
    combined = " ".join(chunk_summaries)
    if len(chunk_summaries) > 1:
        inputs = tokenizer(combined, return_tensors="pt", truncation=True, max_length=1024)
        inputs = {key: value.to(device) for key, value in inputs.items()}
        with torch.inference_mode():
            output = model.generate(**inputs, max_length=max(100, target_sentences * 45),
                                    min_length=max(30, target_sentences * 12), num_beams=4,
                                    no_repeat_ngram_size=3, early_stopping=True)
        combined = tokenizer.decode(output[0], skip_special_tokens=True)
    return combined
