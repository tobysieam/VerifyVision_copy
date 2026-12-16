"""F2 图片入库测试：单图/批量/接口导入、SHA-256 判重与元数据登记。"""

from __future__ import annotations

import io

import pytest
from PIL import Image

from app.data_utils.hashing import is_valid_sha256, sha256_bytes, sha256_file, short_hash
from app.data_utils.importer import ImageImporter, VALID_SOURCES
from app.db.repositories import CaseRepository
from app.errors import NotFoundError, ValidationError


def make_image_bytes(
    size: tuple[int, int] = (64, 48),
    color: tuple[int, int, int] = (30, 120, 210),
    fmt: str = "PNG",
) -> bytes:
    image = Image.new("RGB", size, color)
    buffer = io.BytesIO()
    image.save(buffer, format=fmt)
    return buffer.getvalue()


@pytest.fixture()
def importer(db, settings, audit):
    return ImageImporter(db, settings=settings, audit=audit)


def test_hashing_helpers(tmp_path):
    data = b"verifyvision-demo"
    digest = sha256_bytes(data)
    assert is_valid_sha256(digest) is True
    assert is_valid_sha256("abc") is False
    assert short_hash(digest, 8) == digest[:8]

    path = tmp_path / "payload.bin"
    path.write_bytes(data)
    assert sha256_file(path, chunk_size=4) == digest


def test_single_import_registers_metadata_and_deduplicates(importer, db):
    data = make_image_bytes(size=(64, 48), color=(10, 20, 30))
    first = importer.import_bytes(data, "sample.png", source="audit", operator="auditor")
    assert first.status == "imported"
    assert first.ok is True
    assert first.image_hash == sha256_bytes(data)
    assert first.width == 64
    assert first.height == 48
    assert first.file_path

    stored_path = importer.settings.resolve_path(first.file_path)
    assert stored_path.exists()
    assert stored_path.read_bytes() == data

    record = importer.get_image(first.image_hash)
    assert record["width"] == 64
    assert record["height"] == 48
    assert record["source"] == "audit"
    assert record["file_exists"] is True

    # 相同内容、不同文件名再次导入应判重
    second = importer.import_bytes(data, "renamed.png", source="forensics", operator="auditor")
    assert second.status == "duplicate"
    assert second.image_hash == first.image_hash
    assert second.image_hash is not None
    assert importer.images.count() == 1

    logs = importer.audit.query_logs(action="image.import")
    assert logs["total"] == 2
    targets = " ".join(str(item["target"]) for item in logs["items"])
    assert "imported:1" in targets
    assert "duplicated:1" in targets


def test_import_file_and_directory_batch(importer, tmp_path, db):
    source_dir = tmp_path / "incoming"
    source_dir.mkdir()
    first_bytes = make_image_bytes(size=(50, 40), fmt="PNG", color=(1, 2, 3))
    second_bytes = make_image_bytes(size=(30, 60), fmt="JPEG", color=(200, 100, 50))
    (source_dir / "a.png").write_bytes(first_bytes)
    (source_dir / "b.jpg").write_bytes(second_bytes)
    (source_dir / "a-copy.png").write_bytes(first_bytes)
    (source_dir / "notes.txt").write_text("ignore me", encoding="utf-8")

    single = importer.import_file(source_dir / "a.png", source="api", operator="tester")
    assert single.status == "imported"
    assert single.image_hash == sha256_bytes(first_bytes)

    batch = importer.import_directory(source_dir, source="api", operator="tester")
    assert batch.total == 3
    assert batch.imported == 1
    assert batch.duplicated == 2
    assert batch.failed == 0
    assert batch.skipped == 1
    payload = batch.to_dict()
    assert payload["imported"] == 1
    assert payload["duplicated"] == 2
    assert importer.images.count() == 2

    hashes = {item.image_hash for item in batch.items if item.image_hash}
    assert hashes == {sha256_bytes(first_bytes), sha256_bytes(second_bytes)}


def test_upload_files_mixed_results(importer, db):
    valid = make_image_bytes(size=(20, 20), fmt="PNG")
    batch = importer.import_upload_files(
        [
            ("ok.png", valid),
            ("broken.png", b"not a real image"),
            ("virus.exe", b"MZ...."),
        ],
        source="forensics",
        operator="investigator",
    )
    assert batch.total == 3
    assert batch.imported == 1
    assert batch.duplicated == 0
    assert batch.failed == 2
    statuses = {item.name: item.status for item in batch.items}
    assert statuses == {"ok.png": "imported", "broken.png": "failed", "virus.exe": "failed"}
    failed_item = next(item for item in batch.items if item.name == "virus.exe")
    assert "不支持的图片格式" in failed_item.message
    assert importer.images.count() == 1

    audit_page = importer.audit.query_logs(action="image.import", operator="investigator")
    assert audit_page["total"] == 1
    assert "failed:2" in audit_page["items"][0]["target"]


def test_source_case_and_query_validation(importer, tmp_path):
    assert importer.validate_source("audit") == "audit"
    assert VALID_SOURCES == ("audit", "forensics", "crawl", "api")
    with pytest.raises(ValidationError):
        importer.validate_source("unknown")

    data = make_image_bytes()
    with pytest.raises(NotFoundError):
        importer.import_bytes(data, "a.png", case_id=9999)

    cases = CaseRepository(importer.db)
    case = cases.create("CASE-2026-001", "商品图片审核", created_by="auditor")
    assert cases.get(case["case_id"])["case_no"] == "CASE-2026-001"
    assert cases.count() == 1
    updated = cases.update_status(case["case_id"], "closed")
    assert updated["status"] == "closed"
    assert cases.count(status="closed") == 1

    item = importer.import_bytes(data, "a.png", source="audit", case_id=case["case_id"])
    assert item.status == "imported"
    assert item.case_id == case["case_id"]

    listing = importer.list_images(case_id=case["case_id"])
    assert listing["total"] == 1
    assert listing["items"][0]["case_id"] == case["case_id"]
    assert importer.list_images(keyword=item.image_hash[:8])["total"] == 1
    assert importer.list_images(source="forensics")["total"] == 0
    assert importer.resolve_image_path(item.image_hash).exists()

    with pytest.raises(NotFoundError):
        importer.get_image("0" * 64)
    with pytest.raises(ValidationError):
        importer.import_file(tmp_path / "not-exist.png")


def test_file_size_limit(importer, settings):
    settings.set("detection.max_file_size_mb", 0.00001)
    data = make_image_bytes(size=(100, 100))
    item = importer.import_bytes(data, "big.png")
    assert item.status == "failed"
    assert "超过上限" in item.message
