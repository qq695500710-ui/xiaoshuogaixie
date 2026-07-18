from __future__ import annotations

from pathlib import Path
import re


def split_sentences(paragraph: str) -> list[str]:
    paragraph = paragraph.strip()
    if not paragraph:
        return []
    # Keep sentence-ending punctuation with the sentence
    parts = re.split(r"([。！？…]+)", paragraph)
    out: list[str] = []
    buf = ""
    for i, p in enumerate(parts):
        if i % 2 == 0:
            buf += p
        else:
            buf += p
            s = buf.strip()
            if s:
                out.append(s)
            buf = ""
    tail = buf.strip()
    if tail:
        out.append(tail)
    return out


def merge_sentences_to_segments(sentences: list[str], max_chars: int, min_chars: int) -> list[str]:
    segments: list[str] = []
    buf = ""
    for s in sentences:
        if not buf:
            buf = s
            continue
        if (len(buf) + len(s) <= max_chars) or (len(buf) < min_chars):
            buf += s
        else:
            segments.append(buf.strip())
            buf = s
    if buf:
        if len(buf) < min_chars and segments:
            segments[-1] = (segments[-1] + buf).strip()
        else:
            segments.append(buf.strip())
    return [seg for seg in (seg.strip() for seg in segments) if seg]


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    src = root / "xiaohuo_new.txt"
    out_dir = root / r"xiaoshuo\金陵化龙传-大F化龙传\wanzheng"

    max_chars = 100
    min_chars = 20

    text = src.read_text(encoding="utf-8").replace("\r\n", "\n").replace("\r", "\n")
    # Normalize earlier patch-artifacts like literal "\n+" and leading "+" lines
    text = text.replace("\\n+", "\n").replace("\\n", "\n")
    text = re.sub(r"(?m)^\+\s*", "", text)
    text = re.sub(r"(?m)^\*\*\*\s*End Patch\s*$", "", text)
    lines = text.split("\n")

    segments: list[tuple[int | None, str]] = []
    chapter: int | None = None
    paragraph_lines: list[str] = []

    def flush_paragraph() -> None:
        nonlocal paragraph_lines
        if not paragraph_lines:
            return
        paragraph = "\n".join(paragraph_lines).strip()
        paragraph_lines = []
        if not paragraph:
            return
        sentences = split_sentences(paragraph)
        for seg in merge_sentences_to_segments(sentences, max_chars=max_chars, min_chars=min_chars):
            segments.append((chapter, seg))

    for raw in lines:
        line = raw.strip("\ufeff")

        m = re.match(r"^第(\d+)章\s*", line)
        if m:
            flush_paragraph()
            chapter = int(m.group(1))
            continue

        if line.strip() == "------------":
            continue

        if line.strip() == "":
            flush_paragraph()
            continue

        if re.match(r"^第[一二三四五六七八九十]+卷", line) or line.startswith(("第一卷", "第二卷", "第三卷")):
            continue

        paragraph_lines.append(line)

    flush_paragraph()

    out_dir.mkdir(parents=True, exist_ok=True)

    existing_numbered = sorted(p for p in out_dir.glob("*.txt") if p.stem.isdigit())
    if existing_numbered:
        raise SystemExit(
            f"Abort: found existing numbered txt files in output dir: {[p.name for p in existing_numbered[:10]]}"
        )

    style_prefix = (
        "二维动画漫剧风格，赛璐璐/平涂上色，线条清晰，平面分层，角色与道具保持一致性，动态丰富连贯，避免写实3D渲染；"
        "竖屏9:16（720x1280），镜头以一种运镜为主（固定或跟拍），情绪与光影随剧情变化；"
        "多角色对白+旁白，口型与情绪匹配；加入环境音效与动作音效；背景音乐贴合场景。"
    )

    for i, (ch, content) in enumerate(segments, start=1):
        summary = content if len(content) <= 60 else (content[:60] + "…")
        md: list[str] = []
        md.append(f"# 镜头 {i}（时间线位置：第{ch if ch is not None else '?'}章）")
        md.append("")
        md.append("## 剧情摘要（1～3句）")
        md.append(f"- {summary}")
        md.append("")
        md.append("## Sora 主提示词（必填）")
        md.append(f"- 中文：{style_prefix} 镜头剧情：{content}")
        md.append("")
        md.append("## 画面与视效（2D 动画漫剧）")
        md.append("- 呈现形式：二维绘制平面分层，色块明确，线条稳定。")
        md.append("- 场景：按剧情文本推断地点/时间/天气/主色调，保持与前后镜头一致。")
        md.append("- 运镜：固定或轻微跟拍（二选一为主），避免堆砌。")
        md.append("- 动态与交互：按文本动作做连贯演绎（表情、肢体、道具、环境微动）。")
        md.append("")
        md.append("## 声音设计")
        md.append("### 对白与旁白")
        md.append(f"- 旁白：{content}")
        md.append("- 若含对白：多角色对白，口型匹配，保持固定音色。")
        md.append("### 环境音效")
        md.append("- 按场景添加：风声/雨声/走廊回声/人群底噪/室内空调声等（只选需要的）。")
        md.append("### 动作音效")
        md.append("- 按动作添加：脚步、衣料摩擦、纸张翻动、门开合、物体碰撞等。")
        md.append("### 背景音乐")
        md.append("- 按情绪选择：日常/悬疑/紧张/释然；在转折处淡入淡出。")
        md.append("")
        md.append("## 衔接说明")
        md.append("- 入画：承接上一镜头的动作或场景状态。")
        md.append("- 出画：保留动作延续或情绪悬念，引到下一镜头。")
        md.append("")
        md.append("## 时长建议")
        md.append("- 建议 5～10 秒（优先 5s）。")
        md.append("")

        (out_dir / f"{i}.txt").write_text("\n".join(md), encoding="utf-8")

    print(f"segments_written={len(segments)}")
    print(f"output_dir={out_dir}")


if __name__ == "__main__":
    main()

