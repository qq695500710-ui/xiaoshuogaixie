"""
将 xiaohuo_new.txt 按“通用改写提示词”规则重写为按章拆分的 txt 文件。

特点：
- 读取 xiaoshuo/完整小说用的提示词.md（只抽取关键硬规范段落，避免超长）
- 解析 xiaohuo_new.txt 的章节（允许源文件章号重复/缺失，输出会重新顺序编号）
- 使用 OpenAI 文本模型逐章重写（每章 2000-2200 字为目标）
- 输出到 xiaoshuo/<小说名>/1.txt、2.txt…（若目录不存在自动创建）

Author: 程序员小玖微信:YOUR_CONTACT TG: your_contact
Copyright: 2014-2026
Description: 网站开发定制、脚本定制、反向编程、支付对接等
"""

from __future__ import annotations

import argparse
import json
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

from openai import OpenAI


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = PROJECT_ROOT / "xiaohuo_new.txt"
DEFAULT_RULES = PROJECT_ROOT / r"xiaoshuo\完整小说用的提示词.md"
DEFAULT_OUT_BASE = PROJECT_ROOT / "xiaoshuo"


def _cjk_chars(s: str) -> int:
    return len(re.findall(r"[\u4e00-\u9fff]", s))


def _read_utf8(p: Path) -> str:
    return p.read_text(encoding="utf-8").replace("\r\n", "\n").replace("\r", "\n")


def _slug_folder(name: str) -> str:
    name = re.sub(r"[\\/:*?\"<>|]+", "_", name).strip()
    name = re.sub(r"\s+", " ", name).strip()
    return name or "novel"


def extract_novel_name_from_text(text: str) -> str:
    # Prefer the first 《...》 title
    m = re.search(r"^《(.+?)》\s*$", text, flags=re.M)
    if m:
        return m.group(1).strip()
    # Fallback
    return "未命名小说"


@dataclass(frozen=True)
class Chapter:
    source_heading: str
    source_title: str
    source_body: str


def parse_chapters(text: str) -> list[Chapter]:
    """
    解析源小说中的章节块。允许章号重复/跳号，按出现顺序返回。
    章节标题行格式：第X章  标题（中间空格可变）
    """
    lines = text.split("\n")
    chapter_re = re.compile(r"^第\s*\d+\s*章(?:\s+|[：:]\s*)?(.*)$")

    chapters: list[Chapter] = []
    cur_heading: str | None = None
    cur_title: str | None = None
    cur_lines: list[str] = []

    def flush() -> None:
        nonlocal cur_heading, cur_title, cur_lines
        if cur_heading is None:
            return
        body = "\n".join(cur_lines).strip()
        chapters.append(
            Chapter(
                source_heading=cur_heading.strip(),
                source_title=(cur_title or "").strip(),
                source_body=body,
            )
        )
        cur_heading = None
        cur_title = None
        cur_lines = []

    for raw in lines:
        line = raw.strip("\ufeff")
        if line.strip() == "------------":
            continue
        # skip volume headings
        if re.match(r"^第[一二三四五六七八九十]+卷", line) or line.startswith(("第一卷", "第二卷", "第三卷")):
            continue

        m = chapter_re.match(line)
        if m:
            flush()
            cur_heading = line.strip()
            cur_title = m.group(1).strip()
            continue

        if cur_heading is not None:
            cur_lines.append(raw)

    flush()
    return chapters


def extract_rules_snippet(rules_md: str) -> str:
    """
    从“完整小说用的提示词.md”里抽取关键可执行规则，避免整份文件塞进 prompt。
    优先抽取：
    - 新增：职业作者改稿硬规范
    - 附录A：黄金无限章
    """
    rules_md = rules_md.replace("\r\n", "\n").replace("\r", "\n")

    def grab_between(start_pat: str, end_pat: str | None) -> str:
        m = re.search(start_pat, rules_md)
        if not m:
            return ""
        start = m.start()
        if end_pat:
            m2 = re.search(end_pat, rules_md[m.end() :])
            if m2:
                end = m.end() + m2.start()
                return rules_md[start:end].strip()
        return rules_md[start:].strip()

    part1 = grab_between(r"【新增：职业作者改稿“章结构/字数/镜头感”硬规范", r"\n六、结局完美化")
    part2 = grab_between(r"【附录A：小说黄金无限章 AI 写作提示词", None)
    snippet = "\n\n".join([p for p in [part1, part2] if p])
    if snippet:
        return snippet

    # fallback: take top-level short summary
    return rules_md[:4000]


def build_prompt(
    *,
    rules_snippet: str,
    novel_name: str,
    chapter_index: int,
    total_chapters: int,
    group_role: str,
    source_heading: str,
    source_title: str,
    source_body: str,
    prev_chapter_summary: str | None,
) -> str:
    return (
        "你是一位商业长篇小说职业作者+总编，擅长把草稿重写成可连载的高质量章节。\n"
        "请严格按下面【规则】重写【源章节】，并输出【仅正文】。\n\n"
        f"【小说名】{novel_name}\n"
        f"【当前章序号】第{chapter_index}章 / 共{total_chapters}章（本次重写输出会按顺序编号）\n"
        f"【循环单元角色】{group_role}\n"
        "说明：循环单元角色用于控制节奏：\n"
        "- 黄金章：冲突前置、节奏更快、结尾钩子更硬。\n"
        "- 降温章：节奏稍放缓但仍保留轻微悬念，承接上一段并铺垫下一段。\n\n"
        "【硬性要求】\n"
        "- 输出必须是中文。\n"
        "- 本章目标字数：2000-2200字（中文字符）。\n"
        "- 段落短（黄金章每段≤3行；降温章每段≤4行）。\n"
        "- 开头200-300字内必须落地冲突+行动塑造人设。\n"
        "- 结尾必须有可承接的具体悬念（下一章能立刻接上）。\n"
        "- 不要写大段设定说明，用动作/对话带出。\n"
        "- 绝不OOC：人物动机与能力边界要与前文一致。\n\n"
        "【规则（摘录）】\n"
        f"{rules_snippet}\n\n"
        "【上章摘要（如有）】\n"
        f"{prev_chapter_summary or '（无）'}\n\n"
        "【源章节（需要被重写，不要照抄原句）】\n"
        f"{source_heading}\n"
        f"原标题：{source_title}\n\n"
        f"{source_body.strip()}\n\n"
        "【输出格式】\n"
        "只输出重写后的章节正文（包含：'第X章  标题' 这一行 + 正文）。不要输出任何解释、不要输出规则、不要输出分析。\n"
    )


def detect_group_role(chapter_index: int) -> str:
    # 1-3 黄金，4 降温，循环
    mod = (chapter_index - 1) % 4
    return "黄金章（本组第1-3章）" if mod in (0, 1, 2) else "降温章（本组第4章）"


def call_llm_rewrite(client: OpenAI, model: str, prompt: str, temperature: float) -> str:
    # 使用 Responses API（OpenAI python SDK 2.x）
    resp = client.responses.create(
        model=model,
        input=prompt,
        temperature=temperature,
    )
    # SDK 会提供 output_text 快捷属性
    text = getattr(resp, "output_text", None)
    if isinstance(text, str) and text.strip():
        return text.strip()
    # 兜底解析
    try:
        return json.dumps(resp.model_dump(), ensure_ascii=False)  # type: ignore[attr-defined]
    except Exception:
        return str(resp)


def summarize_for_context(chapter_text: str) -> str:
    # 极简摘要：取前后关键句，保证后续提示可承接（避免额外调用 LLM）
    t = re.sub(r"\s+", " ", chapter_text).strip()
    if len(t) <= 220:
        return t
    return t[:160] + " … " + t[-60:]


def write_chapter_file(out_dir: Path, index: int, chapter_text: str) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    p = out_dir / f"{index}.txt"
    p.write_text(chapter_text.strip() + "\n", encoding="utf-8")
    return p


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default=str(DEFAULT_INPUT), help="源小说 txt（默认 xiaohuo_new.txt）")
    ap.add_argument("--rules", default=str(DEFAULT_RULES), help="提示词规则 md（默认 xiaoshuo/完整小说用的提示词.md）")
    ap.add_argument("--out-base", default=str(DEFAULT_OUT_BASE), help="输出基目录（默认 xiaoshuo/）")
    ap.add_argument("--model", default="gpt-4o-mini", help="用于重写的 OpenAI 文本模型")
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--start", type=int, default=1, help="从第几章开始输出（1-based）")
    ap.add_argument("--end", type=int, default=0, help="输出到第几章结束（0=到最后）")
    ap.add_argument("--force", action="store_true", help="允许覆盖已存在的 1.txt/2.txt...")
    ap.add_argument("--max-retry", type=int, default=2, help="字数不达标时的重试次数")
    args = ap.parse_args()

    input_path = Path(args.input)
    rules_path = Path(args.rules)
    out_base = Path(args.out_base)

    src_text = _read_utf8(input_path)
    novel_name = extract_novel_name_from_text(src_text)
    chapters = parse_chapters(src_text)
    if not chapters:
        raise SystemExit("未解析到任何章节（找不到 '第X章' 标题行）。")

    rules_snippet = extract_rules_snippet(_read_utf8(rules_path))

    # 输出目录：xiaoshuo/<小说名>/
    out_dir = out_base / _slug_folder(novel_name)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 安全：避免覆盖
    existing_numbered = sorted(p for p in out_dir.glob("*.txt") if p.stem.isdigit())
    if existing_numbered and not args.force:
        raise SystemExit(
            f"输出目录已存在编号 txt（例如 {existing_numbered[0].name}），如需覆盖请加 --force：{out_dir}"
        )

    # 章节范围
    start = max(1, int(args.start))
    end = int(args.end) if int(args.end) > 0 else len(chapters)
    end = min(end, len(chapters))

    api_key = os.environ.get("OPENAI_API_KEY", "").strip()
    if not api_key:
        raise SystemExit("缺少 OPENAI_API_KEY 环境变量。请先 setx OPENAI_API_KEY \"sk-...\" 后重开终端，或在当前会话 $env:OPENAI_API_KEY=...。")

    client = OpenAI(api_key=api_key)

    log_path = out_dir / "_rewrite_log.jsonl"
    prev_summary: str | None = None

    for i in range(start, end + 1):
        src = chapters[i - 1]
        group_role = detect_group_role(i)
        prompt = build_prompt(
            rules_snippet=rules_snippet,
            novel_name=novel_name,
            chapter_index=i,
            total_chapters=end - start + 1 if (start > 1 or end < len(chapters)) else len(chapters),
            group_role=group_role,
            source_heading=src.source_heading,
            source_title=src.source_title,
            source_body=src.source_body,
            prev_chapter_summary=prev_summary,
        )

        best_text: str | None = None
        best_score = 10**9
        last_err: str | None = None

        for attempt in range(args.max_retry + 1):
            try:
                out_text = call_llm_rewrite(client, args.model, prompt, temperature=float(args.temperature))
                # 估算字数
                cjk = _cjk_chars(out_text)
                score = abs(2100 - cjk)
                if score < best_score:
                    best_score = score
                    best_text = out_text
                # 达标就收
                if 2000 <= cjk <= 2200:
                    best_text = out_text
                    break
                # 不达标：追加一次“长度修订”指令再试
                prompt = (
                    prompt
                    + "\n\n【长度修订】你上一版字数不在 2000-2200 字范围内。请在不改变剧情事实的前提下重写一次，严格把本章控制在 2000-2200 字。仍然只输出正文。\n"
                )
            except Exception as e:
                last_err = str(e)
                time.sleep(1.0)

        if not best_text:
            raise RuntimeError(f"第{i}章重写失败：{last_err}")

        # 写文件
        saved_path = write_chapter_file(out_dir, i, best_text)
        prev_summary = summarize_for_context(best_text)

        # 写日志（不含 API Key）
        with log_path.open("a", encoding="utf-8") as f:
            f.write(
                json.dumps(
                    {
                        "chapter": i,
                        "source_heading": src.source_heading,
                        "source_title": src.source_title,
                        "saved": str(saved_path),
                        "cjk_chars": _cjk_chars(best_text),
                        "model": args.model,
                        "group_role": group_role,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )

        print(f"[OK] chapter={i} saved={saved_path.name} cjk={_cjk_chars(best_text)}")

    print(f"done. out_dir={out_dir}")


if __name__ == "__main__":
    main()



