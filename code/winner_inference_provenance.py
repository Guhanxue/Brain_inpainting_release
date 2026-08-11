"""Pure helpers for strict winner-inference provenance manifests."""

from __future__ import annotations

import hashlib
import json
import os
import re
import zipfile
from collections import Counter
from pathlib import Path
from typing import BinaryIO, Iterable


MANIFEST_SCHEMA = "brats_winner_inference_manifest_v1"
EXPECTED_CASES = 219
RUN_MARKER = ".winner-inference.running"
_SHA256 = re.compile(r"[0-9a-f]{64}")


def streamed_handle_sha256(handle: BinaryIO) -> str:
    hasher = hashlib.sha256()
    for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
        hasher.update(chunk)
    return hasher.hexdigest()


def streamed_sha256(path: str | Path) -> str:
    with open(path, "rb") as handle:
        return streamed_handle_sha256(handle)


def resolve_top5_checkpoint(directory: str | Path, stored_path: object) -> str:
    if not isinstance(stored_path, str) or not stored_path:
        raise ValueError("top5 checkpoint path must be a non-empty string")
    base = os.path.realpath(directory)
    candidate = stored_path if os.path.isabs(stored_path) else os.path.join(base, stored_path)
    canonical = os.path.realpath(candidate)
    if os.path.commonpath((base, canonical)) != base:
        raise ValueError(f"top5 checkpoint escapes selected directory: {stored_path}")
    if not os.path.isfile(canonical):
        raise FileNotFoundError(canonical)
    return canonical


def require_unique_case_ids(
    case_ids: Iterable[str],
    label: str,
    expected_count: int = EXPECTED_CASES,
) -> list[str]:
    ids = [str(cid) for cid in case_ids]
    counts = Counter(ids)
    duplicates = sorted(cid for cid, count in counts.items() if count > 1)
    if len(ids) != expected_count or len(counts) != expected_count or duplicates:
        raise ValueError(
            f"{label}: expected exactly {expected_count} unique case IDs, "
            f"found rows={len(ids)} unique={len(counts)} duplicates={duplicates[:10]}"
        )
    return sorted(ids)


def case_ids_sha256(case_ids: Iterable[str]) -> str:
    ordered = sorted(str(cid) for cid in case_ids)
    payload = "".join(f"{len(cid)}:{cid}\n" for cid in ordered).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def write_json_atomic(path: str | Path, payload: dict[str, object]) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(f".{output.name}.{os.getpid()}.tmp")
    try:
        with open(temporary, "w", encoding="ascii") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True)
            handle.write("\n")
        os.replace(temporary, output)
    finally:
        temporary.unlink(missing_ok=True)


def validate_checkpoint_records(
    records: object,
    verify_files: bool,
) -> list[dict[str, object]]:
    if not isinstance(records, list) or not records:
        raise ValueError("manifest checkpoints must be a non-empty list")
    validated = []
    paths: set[str] = set()
    digests: set[str] = set()
    for index, raw_record in enumerate(records):
        if not isinstance(raw_record, dict):
            raise ValueError(f"checkpoint record {index} is not an object")
        path = raw_record.get("path")
        digest = raw_record.get("sha256")
        fingerprint = raw_record.get("run_fingerprint")
        train_config = raw_record.get("train_config")
        if not isinstance(path, str) or not path or not os.path.isabs(path):
            raise ValueError(f"checkpoint record {index} has no absolute path")
        canonical = os.path.realpath(path)
        if path != canonical:
            raise ValueError(f"checkpoint record {index} path is not canonical: {path}")
        if canonical in paths:
            raise ValueError(f"duplicate checkpoint path: {canonical}")
        if not isinstance(digest, str) or _SHA256.fullmatch(digest) is None:
            raise ValueError(f"checkpoint record {index} has an invalid SHA256")
        if digest in digests:
            raise ValueError(f"duplicate checkpoint content SHA256: {digest}")
        if not isinstance(fingerprint, str) or _SHA256.fullmatch(fingerprint) is None:
            raise ValueError(f"checkpoint record {index} has an invalid run fingerprint")
        if not isinstance(train_config, dict) or not train_config:
            raise ValueError(f"checkpoint record {index} has no training config")
        if verify_files:
            if not os.path.isfile(canonical):
                raise FileNotFoundError(canonical)
            actual_digest = streamed_sha256(canonical)
            if actual_digest != digest:
                raise ValueError(
                    f"checkpoint SHA256 mismatch for {canonical}: expected {digest}, got {actual_digest}"
                )
        paths.add(canonical)
        digests.add(digest)
        validated.append(raw_record)
    return validated


def validate_case_records(
    records: object,
    expected_files: dict[str, dict[str, str]],
    verify_files: bool,
    expected_count: int = EXPECTED_CASES,
) -> list[dict[str, object]]:
    if not isinstance(records, list):
        raise ValueError("manifest cases must be a list")
    expected_ids = require_unique_case_ids(expected_files, "expected case files", expected_count)
    record_ids = require_unique_case_ids(
        (record.get("case_id") if isinstance(record, dict) else "" for record in records),
        "manifest case records",
        expected_count,
    )
    if record_ids != expected_ids:
        raise ValueError("manifest case records do not match the expected case IDs")

    validated = []
    seen_paths = {kind: set() for kind in ("voided", "mask", "output")}
    for index, raw_record in enumerate(records):
        if not isinstance(raw_record, dict):
            raise ValueError(f"case record {index} is not an object")
        cid = str(raw_record["case_id"])
        expected = expected_files[cid]
        for kind in ("voided", "mask", "output"):
            path_key = f"{kind}_path"
            hash_key = f"{kind}_sha256"
            path = raw_record.get(path_key)
            digest = raw_record.get(hash_key)
            if not isinstance(path, str) or not os.path.isabs(path):
                raise ValueError(f"case record {cid} has no absolute {kind} path")
            canonical = os.path.realpath(path)
            if path != canonical:
                raise ValueError(f"case record {cid} has a non-canonical {kind} path")
            expected_path = os.path.realpath(expected[path_key])
            if canonical != expected_path:
                raise ValueError(f"case record {cid} {kind} path mismatch")
            if canonical in seen_paths[kind]:
                raise ValueError(f"duplicate {kind} path in case records: {canonical}")
            if not isinstance(digest, str) or _SHA256.fullmatch(digest) is None:
                raise ValueError(f"case record {cid} has an invalid {kind} SHA256")
            if verify_files:
                if not os.path.isfile(canonical):
                    raise FileNotFoundError(canonical)
                actual_digest = streamed_sha256(canonical)
                if actual_digest != digest:
                    raise ValueError(
                        f"{kind} SHA256 mismatch for {cid}: expected {digest}, got {actual_digest}"
                    )
            seen_paths[kind].add(canonical)
        validated.append(raw_record)
    return validated


def verify_zip_case_outputs(path: str | Path, case_records: list[dict[str, object]]) -> None:
    expected = {}
    for record in case_records:
        name = Path(str(record["output_path"])).name
        digest = record.get("output_sha256")
        if name in expected:
            raise ValueError(f"duplicate output filename in case records: {name}")
        if not isinstance(digest, str) or _SHA256.fullmatch(digest) is None:
            raise ValueError(f"invalid output SHA256 in case record: {name}")
        expected[name] = digest
    with zipfile.ZipFile(path, "r") as archive:
        names = archive.namelist()
        counts = Counter(names)
        duplicates = sorted(name for name, count in counts.items() if count > 1)
        if len(names) != len(expected) or set(names) != set(expected) or duplicates:
            raise ValueError(
                f"ZIP entry mismatch: entries={len(names)} expected={len(expected)} duplicates={duplicates[:10]}"
            )
        for name in sorted(names):
            with archive.open(name, "r") as handle:
                digest = streamed_handle_sha256(handle)
            if digest != expected[name]:
                raise ValueError(f"ZIP output SHA256 mismatch: {name}")


def validate_manifest(
    manifest: object,
    expected_contract: dict[str, object],
    expected_data_schema: str,
    case_ids: Iterable[str],
    case_files: dict[str, dict[str, str]],
    verify_case_files: bool,
    verify_checkpoint_files: bool,
    expected_count: int = EXPECTED_CASES,
) -> list[dict[str, object]]:
    if not isinstance(manifest, dict):
        raise ValueError("inference manifest must be a JSON object")
    ordered_ids = require_unique_case_ids(case_ids, "manifest case set", expected_count)
    if manifest.get("schema") != MANIFEST_SCHEMA:
        raise ValueError(f"unexpected inference manifest schema: {manifest.get('schema')!r}")
    if manifest.get("data_schema") != expected_data_schema:
        raise ValueError(f"unexpected data schema: {manifest.get('data_schema')!r}")
    if manifest.get("contract") != expected_contract:
        raise ValueError("inference manifest preprocessing contract mismatch")
    if manifest.get("case_count") != expected_count:
        raise ValueError(f"inference manifest case count is {manifest.get('case_count')!r}")
    expected_ids_hash = case_ids_sha256(ordered_ids)
    if manifest.get("case_ids_sha256") != expected_ids_hash:
        raise ValueError("inference manifest case-ID hash mismatch")
    validate_case_records(manifest.get("cases"), case_files, verify_case_files, expected_count)
    records = validate_checkpoint_records(manifest.get("checkpoints"), verify_checkpoint_files)
    if manifest.get("checkpoint_count") != len(records):
        raise ValueError("inference manifest checkpoint count mismatch")
    return records
