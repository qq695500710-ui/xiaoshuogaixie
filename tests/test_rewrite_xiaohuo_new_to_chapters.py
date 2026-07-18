import importlib.util
import sys
from pathlib import Path


def _load_module():
    root = Path(__file__).resolve().parents[1]
    p = root / "scripts" / "rewrite_xiaohuo_new_to_chapters.py"
    spec = importlib.util.spec_from_file_location("rewrite_xiaohuo_new_to_chapters", p)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    # 关键：注册到 sys.modules，避免 dataclasses 解析字符串注解时取不到模块
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)  # type: ignore[attr-defined]
    return mod


def test_extract_novel_name_from_text_prefers_brackets_title():
    mod = _load_module()
    text = "《澜川龙纹》\n\n第1章 标题\n正文\n"
    assert mod.extract_novel_name_from_text(text) == "澜川龙纹"


def test_slug_folder_sanitizes_windows_illegal_chars():
    mod = _load_module()
    # 非法字符会被归一化为下划线，并合并连续非法字符
    assert mod._slug_folder('a/b:c*?"<>|d') == "a_b_c_d"


def test_parse_chapters_basic_and_keeps_order_with_duplicate_numbers():
    mod = _load_module()
    text = "\n".join(
        [
            "《x》",
            "第1章  A",
            "a1",
            "a2",
            "第7章  B",
            "b1",
            "第7章  C",
            "c1",
        ]
    )
    chapters = mod.parse_chapters(text)
    assert [c.source_title for c in chapters] == ["A", "B", "C"]
    assert chapters[0].source_body.strip() == "a1\na2"


def test_extract_rules_snippet_prefers_new_sections_when_present():
    mod = _load_module()
    rules = "\n".join(
        [
            "前言",
            "【新增：职业作者改稿“章结构/字数/镜头感”硬规范（通用，强烈建议开启）】",
            "A1",
            "A2",
            "六、结局完美化",
            "X",
            "【附录A：小说黄金无限章 AI 写作提示词（可直接复制，通用模板）】",
            "B1",
            "B2",
        ]
    )
    snippet = mod.extract_rules_snippet(rules)
    assert "职业作者改稿" in snippet
    assert "黄金无限章" in snippet
    assert "A1" in snippet and "B1" in snippet


def test_detect_group_role_cycles_3_then_1():
    mod = _load_module()
    roles = [mod.detect_group_role(i) for i in range(1, 9)]
    assert roles[0].startswith("黄金章")
    assert roles[1].startswith("黄金章")
    assert roles[2].startswith("黄金章")
    assert roles[3].startswith("降温章")
    assert roles[4].startswith("黄金章")

