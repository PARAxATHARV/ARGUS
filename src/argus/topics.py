"""Document-topic baseline for human-labeled development data."""

import hashlib
import json
from dataclasses import dataclass

import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.pipeline import make_pipeline

from argus.ingestion import DocumentInput, parse_document, read_document


def examples(entries: list[DocumentInput], split: str) -> tuple[list[str], list[str], set[str]]:
    texts, labels, digests = [], [], set()
    for entry in entries:
        if entry.split != split or not entry.topic:
            raise ValueError(f"{entry.document_id}: expected a {split} record with a reviewed topic label")
        data, digest = read_document(entry)
        if digest in digests:
            raise ValueError(f"{entry.document_id}: exact duplicate in {split}")
        spans = parse_document(entry, data)
        texts.append("\n".join(span.text for span in spans))
        labels.append(entry.topic)
        digests.add(digest)
    return texts, labels, digests


def topic_baseline(train: list[DocumentInput], dev: list[DocumentInput]) -> dict:
    if {entry.source_family for entry in train} & {entry.source_family for entry in dev}:
        raise ValueError("Training and development source families must be disjoint")
    train_text, train_labels, train_digests = examples(train, "training")
    dev_text, dev_labels, dev_digests = examples(dev, "development")
    if train_digests & dev_digests:
        raise ValueError("Exact duplicate content across training and development sets")
    classes = sorted(set(train_labels))
    if len(classes) < 2 or set(dev_labels) - set(classes):
        raise ValueError("Training needs at least two topics and must cover all development topics")
    model = make_pipeline(TfidfVectorizer(ngram_range=(1, 2)), LogisticRegression(max_iter=1000))
    model.fit(train_text, train_labels)
    predictions = model.predict(dev_text)
    return {
        "train_documents": len(train_text),
        "dev_documents": len(dev_text),
        "metrics": classification_report(
            dev_labels, predictions, labels=classes, output_dict=True, zero_division=0
        ),
    }


@dataclass
class TopicClassifier:
    """Learned document-text classifier; predicted topic is not a source label."""
    model: object
    key: str
    training_documents: tuple[str, ...]

    def predict(self, text: str) -> dict:
        probabilities = self.model.predict_proba([text])[0]
        labels = self.model.classes_
        scores = {str(label): float(score) for label, score in zip(labels, probabilities, strict=True)}
        return {"topic": max(scores, key=scores.get), "probabilities": scores,
                "model_key": self.key, "status": "predicted_unreviewed"}


def fit_topic_classifier(train: list[DocumentInput]) -> TopicClassifier:
    ordered = sorted(train, key=lambda item: item.document_id)
    if len({item.document_id for item in ordered}) != len(ordered):
        raise ValueError("Duplicate training document IDs")
    texts, labels, digests = examples(ordered, "training")
    if len(set(labels)) < 2:
        raise ValueError("Training requires at least two topics")
    configuration = {
        "algorithm": "tfidf-word-1-2-logistic-regression-v1",
        "sklearn": sklearn.__version__, "max_iter": 1000, "random_state": 0,
        "training": [{"id": item.document_id, "family": item.source_family,
                      "label": label, "text_sha256": hashlib.sha256(text.encode()).hexdigest()}
                     for item, label, text in zip(ordered, labels, texts, strict=True)],
        "raw_sha256": sorted(digests),
    }
    key = hashlib.sha256(json.dumps(configuration, sort_keys=True).encode()).hexdigest()
    model = make_pipeline(TfidfVectorizer(ngram_range=(1, 2)),
                          LogisticRegression(max_iter=1000, random_state=0))
    model.fit(texts, labels)
    return TopicClassifier(model, key, tuple(item.document_id for item in ordered))


def assess_topic_classifier(classifier, train, dev):
    if {entry.source_family for entry in train} & {entry.source_family for entry in dev}:
        raise ValueError("Training and development source families must be disjoint")
    _, _, train_digests = examples(train, "training")
    texts, labels, dev_digests = examples(dev, "development")
    if train_digests & dev_digests:
        raise ValueError("Exact duplicate content across training and development sets")
    classes = sorted(set(item.topic for item in train))
    if not labels or set(labels) - set(classes):
        raise ValueError("Development labels must be covered by training")
    predictions = [classifier.predict(text)["topic"] for text in texts]
    return {
        "train_documents": len(train), "dev_documents": len(dev),
        "dev_classes_missing": sorted(set(classes) - set(labels)),
        "metrics": classification_report(labels, predictions, labels=classes,
                                         output_dict=True, zero_division=0),
        "predictions": [{"document_id": item.document_id, "reference_topic": label,
                         "predicted_topic": prediction}
                        for item, label, prediction in zip(dev, labels, predictions, strict=True)],
    }
