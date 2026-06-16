from __future__ import annotations

import re


def chunk_cv(text: str, chunk_size: int = 500, chunk_overlap: int = 100) -> list[str]:
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive.")
    if chunk_overlap < 0:
        raise ValueError("chunk_overlap cannot be negative.")
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size.")

    cleaned = re.sub(r"\n{3,}", "\n\n", text.strip())
    if not cleaned:
        return []

    blocks = _split_blocks(cleaned)
    chunks: list[str] = []
    current = ""

    for block in blocks:
        if len(block) > chunk_size:
            if current:
                chunks.append(current.strip())
                current = ""
            chunks.extend(_split_long_block(block, chunk_size, chunk_overlap))
            continue

        candidate = f"{current}\n\n{block}".strip() if current else block
        if len(candidate) <= chunk_size:
            current = candidate
        else:
            chunks.append(current.strip())
            current = _with_overlap(current, chunk_overlap, block)

    if current:
        chunks.append(current.strip())

    return [chunk for chunk in chunks if chunk]


def _split_blocks(text: str) -> list[str]:
    blocks = re.split(r"\n\s*\n", text)
    if len(blocks) == 1:
        blocks = text.splitlines()
    return [block.strip() for block in blocks if block.strip()]


def _split_long_block(block: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    chunks: list[str] = []
    start = 0
    while start < len(block):
        end = min(start + chunk_size, len(block))
        if end < len(block):
            boundary = max(block.rfind(". ", start, end), block.rfind("\n", start, end))
            if boundary > start + chunk_size // 2:
                end = boundary + 1
        chunks.append(block[start:end].strip())
        if end >= len(block):
            break
        start = max(0, end - chunk_overlap)
    return chunks


def _with_overlap(previous: str, chunk_overlap: int, next_block: str) -> str:
    if chunk_overlap == 0:
        return next_block
    tail = previous[-chunk_overlap:].strip()
    return f"{tail}\n\n{next_block}".strip()
