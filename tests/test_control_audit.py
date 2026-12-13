from argus.control_audit import audit
from argus.corpus import Corpus
from test_corpus import FixtureEncoder, entry


def test_removal_control_audit_detects_changed_retained_documents(tmp_path):
    full = Corpus(tmp_path / "full.sqlite3")
    control = Corpus(tmp_path / "control.sqlite3")
    source = tmp_path / "retained.html"
    source.write_text("<main><p>Graphite.</p></main>")
    bridge = tmp_path / "bridge.html"
    bridge.write_text("<main><p>Nickel.</p></main>")
    encoder = FixtureEncoder()
    full.ingest(entry(source, split="development"), encoder)
    full.ingest(entry(bridge, split="development"), encoder)
    control.ingest(entry(source, split="development"), encoder)
    result = audit(full, 2, control, 1, ["bridge"])
    assert result["content_control_matches"]
    assert result["byte_identical_vectors"]
    assert result["removed_documents"] == ["bridge"]
    source.write_text("<main><p>Graphite revised.</p></main>")
    control.ingest(entry(source, split="development"), encoder)
    result = audit(full, 2, control, 2, ["bridge"])
    assert not result["content_control_matches"]
    assert result["changed_documents"] == ["retained"]
