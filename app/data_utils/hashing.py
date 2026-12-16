"""文件内容 SHA-256 哈希工具（F2 判重基础）。"""

from __future__ import annotations

import hashlib
from pathlib import Path

CHUNK_SIZE = 1024 * 1024


def sha256_bytes(data: bytes) -> str:
    """计算字节内容的 SHA-256 十六进制摘要。"""
    if not isinstance(data, (bytes, bytearray, memoryview)):
        raise TypeError("sha256_bytes 仅接受字节类型")
    return hashlib.sha256(bytes(data)).hexdigest()


def sha256_file(path: Path | str, *, chunk_size: int = CHUNK_SIZE) -> str:
    """流式计算文件 SHA-256，避免一次性读入大文件。"""
    file_path = Path(path)
    digest = hashlib.sha256()
    with file_path.open("rb") as handle:
        while True:
            block = handle.read(max(1024, int(chunk_size)))
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def is_valid_sha256(value: str) -> bool:
    """判断字符串是否为 64 位十六进制 SHA-256 摘要。"""
    if not isinstance(value, str) or len(value) != 64:
        return False
    return all(ch in "0123456789abcdef" for ch in value)


def short_hash(value: str, length: int = 12) -> str:
    """返回哈希前缀，便于日志与界面展示。"""
    length = max(4, min(int(length), len(value)))
    return value[:length]
