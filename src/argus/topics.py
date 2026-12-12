"""Document-topic baseline for human-labeled development data."""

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
