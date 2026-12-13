"""Pinned transformer NER with offsets into the original evidence text."""

from pathlib import Path

MODEL_ID = "dslim/distilbert-NER"
MODEL_REVISION = "dfa2838a127384aabb82ed7719e16dab84c42a2a"


class DistilBertNER:
    def __init__(self, cache: Path, *, prepare: bool = False):
        from transformers import AutoModelForTokenClassification, AutoTokenizer, pipeline

        options = {
            "revision": MODEL_REVISION,
            "cache_dir": str(cache),
            "local_files_only": not prepare,
            "trust_remote_code": False,
        }
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, **options)
        model = AutoModelForTokenClassification.from_pretrained(MODEL_ID, use_safetensors=True, **options)
        if not self.tokenizer.is_fast:
            raise ValueError("NER requires token offsets from a fast tokenizer.")
        self.max_tokens = min(self.tokenizer.model_max_length, model.config.max_position_embeddings)
        self.classifier = pipeline("token-classification", model=model, tokenizer=self.tokenizer,
                                   aggregation_strategy="first", device=-1)

    def mentions(self, text: str) -> list[dict]:
        if len(self.tokenizer(text, truncation=False, verbose=False).input_ids) > self.max_tokens:
            raise ValueError("Evidence window exceeds the NER token limit.")
        mentions = []
        for prediction in self.classifier(text):
            start, end = prediction["start"], prediction["end"]
            if 0 <= start < end <= len(text):
                mentions.append({"start": start, "end": end, "text": text[start:end],
                                 "label": prediction["entity_group"]})
        return mentions
