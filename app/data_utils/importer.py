"""F2 图片入库：单图/批量/接口导入、SHA-256 判重与元数据登记。"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Sequence

from app.audit.logger import AuditLogger
from app.data_utils.hashing import sha256_bytes
from app.data_utils.preprocess import inspect_image
from app.db.connection import Database, get_database
from app.db.repositories import CaseRepository, ImageRepository
from app.errors import NotFoundError, ValidationError

VALID_SOURCES: tuple[str, ...] = ("audit", "forensics", "crawl", "api")
SOURCE_LABELS: dict[str, str] = {
    "audit": "审核",
    "forensics": "取证",
    "crawl": "抓取",
    "api": "接口",
}


@dataclass
class ImportItem:
    """单张图片的入库结果。"""

    name: str
    status: str
    image_hash: str | None = None
    file_path: str | None = None
    width: int | None = None
    height: int | None = None
    source: str = "audit"
    case_id: int | None = None
    message: str = ""

    @property
    def ok(self) -> bool:
        return self.status in {"imported", "duplicate"}

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "status": self.status,
            "image_hash": self.image_hash,
            "file_path": self.file_path,
            "width": self.width,
            "height": self.height,
            "source": self.source,
            "case_id": self.case_id,
            "message": self.message,
        }


@dataclass
class ImportBatchResult:
    """批量入库汇总结果。"""

    source: str
    case_id: int | None = None
    items: list[ImportItem] = field(default_factory=list)
    skipped: int = 0

    @property
    def total(self) -> int:
        return len(self.items)

    @property
    def imported(self) -> int:
        return sum(1 for item in self.items if item.status == "imported")

    @property
    def duplicated(self) -> int:
        return sum(1 for item in self.items if item.status == "duplicate")

    @property
    def failed(self) -> int:
        return sum(1 for item in self.items if item.status == "failed")

    def to_dict(self) -> dict[str, Any]:
        return {
            "source": self.source,
            "case_id": self.case_id,
            "total": self.total,
            "imported": self.imported,
            "duplicated": self.duplicated,
            "failed": self.failed,
            "skipped": self.skipped,
            "items": [item.to_dict() for item in self.items],
        }


class ImageImporter:
    """图片入库服务：校验、判重、落盘、登记元数据并写入审计日志。"""

    def __init__(
        self,
        db: Database | None = None,
        *,
        settings: Any | None = None,
        audit: AuditLogger | None = None,
    ) -> None:
        self.db = db or get_database()
        if settings is None:
            from app.config import get_settings

            settings = get_settings()
        self.settings = settings
        self.images = ImageRepository(self.db)
        self.cases = CaseRepository(self.db)
        self.audit = audit or AuditLogger(self.db)

    # ---------- 参数校验 ----------
    @property
    def upload_dir(self) -> Path:
        return self.settings.upload_dir

    @property
    def max_file_bytes(self) -> int:
        return int(float(self.settings.get("detection.max_file_size_mb", 20)) * 1024 * 1024)

    def _allowed_extensions(self) -> set[str]:
        extensions = self.settings.get("detection.allowed_extensions", [])
        return {str(ext).lower() for ext in extensions}

    @staticmethod
    def validate_source(source: str) -> str:
        value = (source or "").strip().lower()
        if value not in VALID_SOURCES:
            raise ValidationError(
                f"非法图片来源: {source}",
                details={"allowed": list(VALID_SOURCES)},
            )
        return value

    def _validate_case(self, case_id: int | None) -> int | None:
        if case_id is None or case_id == "" or case_id == 0:
            return None
        try:
            normalized = int(case_id)
        except (TypeError, ValueError) as exc:
            raise ValidationError(f"非法案件编号: {case_id}") from exc
        if self.cases.get(normalized) is None:
            raise NotFoundError(f"案件不存在: {case_id}")
        return normalized

    def _validate_filename(self, filename: str) -> str:
        clean_name = Path(str(filename or "")).name.strip()
        if not clean_name:
            raise ValidationError("文件名不能为空")
        extension = Path(clean_name).suffix.lower()
        if extension not in self._allowed_extensions():
            raise ValidationError(
                f"不支持的图片格式: {extension or '(无后缀)'}",
                details={"allowed": sorted(self._allowed_extensions())},
            )
        return extension

    # ---------- 落盘 ----------
    def _store_file(self, image_hash: str, extension: str, data: bytes) -> tuple[Path, str]:
        directory = self.upload_dir / image_hash[:2]
        directory.mkdir(parents=True, exist_ok=True)
        target = directory / f"{image_hash}{extension}"
        if not target.exists():
            tmp_path = target.with_name(f"{target.name}.{id(data)}.tmp")
            tmp_path.write_bytes(data)
            tmp_path.replace(target)
        try:
            stored_path = str(target.resolve().relative_to(self.settings.root_dir))
        except ValueError:
            stored_path = str(target.resolve())
        return target, stored_path

    # ---------- 单张入库 ----------
    def _import_one(
        self,
        data: bytes,
        filename: str,
        *,
        source: str,
        case_id: int | None,
    ) -> ImportItem:
        item = ImportItem(name=Path(str(filename)).name or "unknown", status="failed", source=source, case_id=case_id)
        try:
            extension = self._validate_filename(filename)
            if not data:
                raise ValidationError("文件内容为空")
            if len(data) > self.max_file_bytes:
                limit_mb = len(data) / (1024 * 1024)
                raise ValidationError(
                    f"文件体积 {limit_mb:.1f} MB 超过上限 {self.settings.get('detection.max_file_size_mb', 20)} MB"
                )
            image_hash = sha256_bytes(data)
            existing = self.images.get(image_hash)
            if existing is not None:
                return ImportItem(
                    name=item.name,
                    status="duplicate",
                    image_hash=image_hash,
                    file_path=existing["file_path"],
                    width=int(existing["width"]),
                    height=int(existing["height"]),
                    source=source,
                    case_id=existing.get("case_id"),
                    message="内容哈希已存在，已跳过重复入库",
                )
            metadata = inspect_image(data)
            _, stored_path = self._store_file(image_hash, extension, data)
            try:
                self.images.insert(
                    image_hash=image_hash,
                    file_path=stored_path,
                    width=metadata.width,
                    height=metadata.height,
                    source=source,
                    case_id=case_id,
                )
            except Exception:
                # 数据库写入失败时尽量清理刚写入的文件，避免产生孤儿文件
                stored_file = self.settings.resolve_path(stored_path)
                if stored_file.exists():
                    try:
                        stored_file.unlink()
                    except OSError:
                        pass
                raise
            return ImportItem(
                name=item.name,
                status="imported",
                image_hash=image_hash,
                file_path=stored_path,
                width=metadata.width,
                height=metadata.height,
                source=source,
                case_id=case_id,
                message="入库成功",
            )
        except ValidationError as exc:
            item.message = str(exc)
            return item
        except Exception as exc:  # 兜底：单张失败不影响整批
            item.message = f"入库失败: {exc}"
            return item

    def import_bytes(
        self,
        data: bytes,
        filename: str,
        *,
        source: str = "audit",
        case_id: int | None = None,
        operator: str = "system",
    ) -> ImportItem:
        """接口导入入口：接收字节流并登记元数据。"""
        clean_source = self.validate_source(source)
        clean_case_id = self._validate_case(case_id)
        item = self._import_one(data, filename, source=clean_source, case_id=clean_case_id)
        self.audit.log_image_import(
            operator,
            imported=1 if item.status == "imported" else 0,
            duplicated=1 if item.status == "duplicate" else 0,
            failed=1 if item.status == "failed" else 0,
            source=clean_source,
        )
        return item

    def import_file(
        self,
        path: Path | str,
        *,
        source: str = "audit",
        case_id: int | None = None,
        operator: str = "system",
    ) -> ImportItem:
        """单图导入入口：从本地文件读取。"""
        clean_source = self.validate_source(source)
        clean_case_id = self._validate_case(case_id)
        file_path = Path(path)
        if not file_path.exists() or not file_path.is_file():
            raise ValidationError(f"图片文件不存在: {file_path}", error_code="image_not_found")
        data = file_path.read_bytes()
        item = self._import_one(data, file_path.name, source=clean_source, case_id=clean_case_id)
        self.audit.log_image_import(
            operator,
            imported=1 if item.status == "imported" else 0,
            duplicated=1 if item.status == "duplicate" else 0,
            failed=1 if item.status == "failed" else 0,
            source=clean_source,
        )
        return item

    # ---------- 批量入库 ----------
    def _run_batch(
        self,
        payloads: Iterable[tuple[str, bytes]],
        *,
        source: str,
        case_id: int | None,
        operator: str,
        skipped: int = 0,
    ) -> ImportBatchResult:
        result = ImportBatchResult(source=source, case_id=case_id, skipped=skipped)
        for filename, data in payloads:
            result.items.append(self._import_one(data, filename, source=source, case_id=case_id))
        self.audit.log_image_import(
            operator,
            imported=result.imported,
            duplicated=result.duplicated,
            failed=result.failed,
            source=source,
        )
        return result

    def import_upload_files(
        self,
        files: Sequence[tuple[str, bytes]],
        *,
        source: str = "audit",
        case_id: int | None = None,
        operator: str = "system",
    ) -> ImportBatchResult:
        """批量接口导入：接收 (文件名, 字节流) 列表。"""
        clean_source = self.validate_source(source)
        clean_case_id = self._validate_case(case_id)
        return self._run_batch(files, source=clean_source, case_id=clean_case_id, operator=operator)

    def import_directory(
        self,
        directory: Path | str,
        *,
        recursive: bool = False,
        source: str = "audit",
        case_id: int | None = None,
        operator: str = "system",
        limit: int | None = None,
    ) -> ImportBatchResult:
        """目录批量导入：仅处理允许的图片扩展名，其余文件计入 skipped。"""
        clean_source = self.validate_source(source)
        clean_case_id = self._validate_case(case_id)
        base = Path(directory)
        if not base.exists() or not base.is_dir():
            raise ValidationError(f"目录不存在: {base}", error_code="directory_not_found")
        allowed = self._allowed_extensions()
        candidates = sorted(base.rglob("*") if recursive else base.iterdir())
        payloads: list[tuple[str, bytes]] = []
        skipped = 0
        for candidate in candidates:
            if not candidate.is_file():
                continue
            if candidate.suffix.lower() not in allowed:
                skipped += 1
                continue
            if limit is not None and len(payloads) >= int(limit):
                skipped += 1
                continue
            payloads.append((candidate.name, candidate.read_bytes()))
        return self._run_batch(
            payloads,
            source=clean_source,
            case_id=clean_case_id,
            operator=operator,
            skipped=skipped,
        )

    # ---------- 查询 ----------
    def list_images(
        self,
        *,
        source: str | None = None,
        case_id: int | None = None,
        keyword: str | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> dict[str, Any]:
        records = self.images.list_images(
            source=source,
            case_id=case_id,
            keyword=keyword,
            limit=limit,
            offset=offset,
        )
        total = self.images.count(source=source, case_id=case_id, keyword=keyword)
        items = []
        for record in records:
            resolved = self.settings.resolve_path(record["file_path"])
            entry = dict(record)
            entry["file_exists"] = resolved.exists()
            items.append(entry)
        return {
            "items": items,
            "total": total,
            "limit": int(limit),
            "offset": int(offset),
        }

    def get_image(self, image_hash: str) -> dict[str, Any]:
        record = self.images.get(image_hash)
        if record is None:
            raise NotFoundError(f"图片不存在: {image_hash}")
        entry = dict(record)
        entry["file_exists"] = self.settings.resolve_path(record["file_path"]).exists()
        return entry

    def resolve_image_path(self, image_hash: str) -> Path:
        record = self.get_image(image_hash)
        return self.settings.resolve_path(record["file_path"])
