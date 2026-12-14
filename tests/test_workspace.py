from datetime import date
import hashlib

import pytest

from argus.workspace import store_upload


def metadata():
    return {"document_id": "test", "format": "csv", "title": "Test", "issuer": "Test",
            "source_url": "https://example.org/test", "publication_date": date(2020, 1, 1),
            "retrieved_date": date(2020, 1, 2), "source_family": "fixture",
            "license": "Test fixture", "access": "local_only"}


def test_upload_content_address_and_reuse(tmp_path):
    data = b"name,value\nA,1\n"
    result = store_upload(data, metadata(), tmp_path)
    assert result.path.name == hashlib.sha256(data).hexdigest() + ".csv"
    assert result.path.read_bytes() == data
    assert store_upload(data, metadata(), tmp_path) == result


def test_upload_invalid_metadata_no_write(tmp_path):
    with pytest.raises(ValueError):
        store_upload(b"a,b\n", {**metadata(), "document_id": "../bad"}, tmp_path)
    assert not list(tmp_path.iterdir())


def test_upload_rejects_empty(tmp_path):
    with pytest.raises(ValueError):
        store_upload(b"", metadata(), tmp_path)
