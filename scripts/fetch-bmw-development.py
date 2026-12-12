"""Download and validate missing inputs for the BMW development manifest."""

import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import BadZipFile, ZipFile

from argus.ingestion import MAX_BYTES, DocumentInput, manifest_entries, parse_document, read_document

MANIFEST = Path(__file__).resolve().parents[1] / "data/manifest.bmw-development.jsonl"
USGS_ARCHIVE = (
    "https://www.sciencebase.gov/catalog/file/get/677eaf95d34e760b392c4970"
    "?f=__disk__e1%2Fab%2F32%2Fe1ab32df12627a6bd9b4f888ecc1d5d048529dde"
)
USGS_CSV = "mcs2025-lithium_salient.csv"


def acquire(entry: DocumentInput) -> tuple[str, bool]:
    try:
        if entry.path.exists():
            data, _ = read_document(entry)
            parse_document(entry, data)
            return f"kept {entry.document_id}", True

        entry.path.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=entry.path.parent) as temp:
            target = Path(temp) / "source"
            from_archive = entry.document_id == "lithium-usgs-2025-statistics"
            source = USGS_ARCHIVE if from_archive else str(entry.source_url)
            subprocess.run(
                ["curl", "-fsSL", "--proto", "=https", "--proto-redir", "=https", "--max-time", "40",
                 "--max-filesize", str(MAX_BYTES), "-o", str(target), source],
                check=True, capture_output=True, text=True,
            )
            if from_archive:
                with ZipFile(target) as archive:
                    member = archive.getinfo(USGS_CSV)
                    if not 0 < member.file_size <= MAX_BYTES:
                        raise ValueError(f"Invalid byte count for {USGS_CSV}")
                    contents = archive.read(member)
                target.write_bytes(contents)
            data, _ = read_document(entry.model_copy(update={"path": target}))
            parse_document(entry, data)
            target.replace(entry.path)
        return f"downloaded {entry.document_id}", True
    except subprocess.CalledProcessError as exc:
        return f"failed {entry.document_id}: {exc.stderr.strip()}", False
    except (OSError, ValueError, BadZipFile, KeyError) as exc:
        return f"failed {entry.document_id}: {exc}", False


def main() -> int:
    entries = manifest_entries(MANIFEST)
    failures = 0
    with ThreadPoolExecutor(max_workers=4) as executor:
        for message, succeeded in executor.map(acquire, entries):
            print(message, flush=True)
            failures += not succeeded
    print(f"Validated {len(entries) - failures}/{len(entries)} source files.")
    return int(failures > 0)


if __name__ == "__main__":
    raise SystemExit(main())
