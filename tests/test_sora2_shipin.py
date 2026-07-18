from __future__ import annotations

from importlib.machinery import SourceFileLoader
from pathlib import Path
from types import ModuleType


def _load_module(tmp_path: Path) -> ModuleType:
    # Load the hyphenated filename module: sora-2-shipin.py
    project_root = Path(__file__).resolve().parents[1]
    path = project_root / "sora-2-shipin.py"
    loader = SourceFileLoader("sora_2_shipin", str(path))
    mod = loader.load_module()  # type: ignore[deprecated-call]
    return mod


def test_extract_sora_prompt_cn_happy_path() -> None:
    mod = _load_module(Path("."))
    s = """
# 镜头 1

## Sora 主提示词（必填）
- 中文：二维动画漫剧风格…… 镜头剧情：这里发生了一件事。
- English keywords: 2D anime
"""
    out = mod.extract_sora_prompt_cn(s)
    assert "二维动画漫剧风格" in out
    assert "镜头剧情：这里发生了一件事。" in out


def test_extract_sora_prompt_cn_fallback() -> None:
    mod = _load_module(Path("."))
    s = "没有结构，但有镜头剧情：A 发生。"
    out = mod.extract_sora_prompt_cn(s)
    assert "镜头剧情" in out or out


def test_sorted_segment_files_numeric_sort(tmp_path: Path) -> None:
    mod = _load_module(tmp_path)
    (tmp_path / "10.txt").write_text("x", encoding="utf-8")
    (tmp_path / "2.txt").write_text("x", encoding="utf-8")
    (tmp_path / "1.txt").write_text("x", encoding="utf-8")
    (tmp_path / "abc.txt").write_text("x", encoding="utf-8")
    got = [p.name for p in mod._sorted_segment_files(tmp_path)]
    assert got == ["1.txt", "2.txt", "10.txt"]


def test_normalize_segment_filename() -> None:
    mod = _load_module(Path("."))
    assert mod._normalize_segment_filename("00001.txt") == "1.txt"
    assert mod._normalize_segment_filename("0010.TXT") == "10.txt"
    assert mod._normalize_segment_filename("1.txt") == "1.txt"
    assert mod._normalize_segment_filename("abc.txt") == "abc.txt"


def test_normalize_seconds() -> None:
    mod = _load_module(Path("."))
    assert mod.normalize_seconds(4) == "4"
    assert mod.normalize_seconds(8) == "8"
    assert mod.normalize_seconds(12) == "12"
    assert mod.normalize_seconds(5) in ("4", "8")
    assert mod.normalize_seconds(999) == "12"

