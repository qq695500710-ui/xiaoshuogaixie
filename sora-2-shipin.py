"""
Sora-2 视频生成可视化脚本（Gradio）

Author: 程序员小玖微信:YOUR_CONTACT TG: your_contact
Copyright: 2014-2026
Description: 网站开发定制、脚本定制、反向编程、支付对接等
"""

from __future__ import annotations

import base64
import json
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import gradio as gr
import httpx


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_SEGMENTS_DIR = PROJECT_ROOT / r"xiaoshuo\金陵化龙传-大F化龙传\wanzheng"
DEFAULT_OUT_DIR = PROJECT_ROOT / r"xiaoshuo\金陵化龙传-大F化龙传\shipin"

OPENAI_BASE_URL = "https://api.openai.com"
DEFAULT_MODEL = "sora-2"
ALLOWED_SECONDS = (4, 8, 12)
DEFAULT_SECONDS = 12


def _sorted_segment_files(directory: Path) -> list[Path]:
    if not directory.exists():
        return []
    files = [p for p in directory.glob("*.txt") if p.is_file() and p.stem.isdigit()]
    files.sort(key=lambda p: int(p.stem))
    return files


def _read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8")

def normalize_openai_api_key(raw: str) -> str:
    """
    规范化用户粘贴的 API Key：
    - 支持直接粘贴 sk-... 或者粘贴 'Bearer sk-...'
    - 去掉引号、空白
    - 若包含非 ASCII 字符（常见：把中文说明一起粘贴进来了），给出明确报错
    """
    s = (raw or "").strip().strip('"').strip("'").strip()
    if s.lower().startswith("bearer "):
        s = s.split(" ", 1)[1].strip()

    # 去掉中间空白（用户常复制时带空格/换行）
    s = re.sub(r"\s+", "", s)

    if not s:
        raise ValueError("API Key 不能为空，请粘贴形如 sk-... 的 Key")

    try:
        s.encode("ascii")
    except UnicodeEncodeError:
        raise ValueError("API Key 包含非英文字符/全角字符，请只粘贴纯 sk-...（不要带中文说明/引号/前后缀）")

    # 兼容新旧 Key 形式：只做最基本的前缀校验
    # 常见误用：Anthropic/Claude key（会导致 OpenAI 401 invalid_api_key）
    if s.startswith("sk-ant-"):
        raise ValueError("检测到你粘贴的是 `sk-ant-...`（看起来是 Claude/Anthropic 的 Key），请换成 OpenAI 官方的 `sk-...` / `sk-proj-...` Key")

    if not (s.startswith("sk-") or s.startswith("sess-") or s.startswith("rk-")):
        # 有些组织 Key 可能不同前缀，但一般仍是 ASCII；这里不给强拦截，提示即可
        pass
    return s


def normalize_seconds(seconds: int) -> str:
    """
    OpenAI 官方 Videos API 当前仅支持 seconds in {4, 8, 12}。
    UI 里会限制选择，但这里也做兜底归一。
    """
    try:
        s = int(seconds)
    except Exception:
        return str(DEFAULT_SECONDS)
    if s in ALLOWED_SECONDS:
        return str(s)
    # 归一到最近的合法值
    nearest = min(ALLOWED_SECONDS, key=lambda x: abs(x - s))
    return str(nearest)


def extract_sora_prompt_cn(segment_text: str) -> str:
    """
    从分段文件中提取可直接提交给 Sora 的中文提示词。
    期望格式：
      ## Sora 主提示词
      - 中文：....
    """
    text = segment_text.replace("\r\n", "\n").replace("\r", "\n")

    # 优先：定位到“## Sora 主提示词”小节后，找“- 中文：...”
    idx = text.find("## Sora 主提示词")
    search_area = text[idx:] if idx != -1 else text

    m = re.search(r"(?m)^\s*-\s*中文：\s*(.+?)\s*$", search_area)
    if m:
        return m.group(1).strip()

    # 兼容：如果没有“- 中文：”，尝试用“镜头剧情：...”作为提示词主体
    m2 = re.search(r"镜头剧情：(.+)", search_area)
    if m2:
        return m2.group(0).strip()

    # 兜底：返回原文（避免空提示词）
    return text.strip()


def _is_billing_hard_limit_error(e: Exception) -> bool:
    """
    检测 OpenAI 返回的“账单硬上限”错误。
    该错误一旦出现，继续批量请求只会全部失败，应该立刻停止。
    """
    msg = str(e) or ""
    return (
        "billing_hard_limit_reached" in msg
        or "billing_hard_limit" in msg
        or "Billing hard limit has been reached" in msg
    )


@dataclass(frozen=True)
class VideoResult:
    video_bytes: bytes
    filename: str
    mime: str = "video/mp4"


class OpenAISoraClient:
    def __init__(self, api_key: str, base_url: str = OPENAI_BASE_URL, timeout_s: float = 60.0) -> None:
        api_key = normalize_openai_api_key(api_key)
        self._api_key = api_key
        self._base_url = base_url.rstrip("/")
        self._client = httpx.Client(
            base_url=self._base_url,
            timeout=httpx.Timeout(timeout_s, connect=30.0),
            headers={
                "Authorization": f"Bearer {self._api_key}",
                "Content-Type": "application/json",
            },
        )

    def close(self) -> None:
        self._client.close()

    def _raise_for_error(self, resp: httpx.Response) -> None:
        if resp.status_code < 400:
            return
        try:
            payload = resp.json()
            msg = json.dumps(payload, ensure_ascii=False)
        except Exception:
            msg = resp.text
        raise RuntimeError(f"HTTP {resp.status_code} {resp.request.method} {resp.request.url}\n{msg}")

    def submit(self, *, prompt: str, model: str, duration: int, size: str) -> str:
        # OpenAI 官方：POST /v1/videos
        url = "/v1/videos"
        seconds = normalize_seconds(duration)
        payload: dict[str, Any] = {
            "model": model,
            "prompt": prompt,
            "seconds": seconds,
            "size": size,
        }
        resp = self._client.post(url, json=payload)
        self._raise_for_error(resp)
        data = resp.json()
        # 常见字段：{"id": "...", "status": "..."} 或 {"data":[{"id": "..."}]}
        if isinstance(data, dict) and isinstance(data.get("id"), str):
            return data["id"]
        if isinstance(data, dict) and isinstance(data.get("data"), list) and data["data"] and isinstance(data["data"][0], dict):
            if isinstance(data["data"][0].get("id"), str):
                return data["data"][0]["id"]
        raise RuntimeError(f"无法从返回中解析任务 id：{data}")

    def poll_until_done(
        self,
        *,
        task_id: str,
        poll_interval_s: float = 2.0,
        timeout_s: float = 900.0,
    ) -> dict[str, Any]:
        start = time.time()
        last: dict[str, Any] | None = None
        endpoints = [f"/v1/videos/{task_id}"]
        while True:
            if time.time() - start > timeout_s:
                raise TimeoutError(f"等待超时（{timeout_s}s），最后状态：{last}")

            err: Exception | None = None
            for ep in endpoints:
                try:
                    resp = self._client.get(ep)
                    self._raise_for_error(resp)
                    last = resp.json()
                    break
                except Exception as e:
                    err = e
                    continue

            if last is None:
                raise RuntimeError(f"轮询失败：{err}")

            status = (last.get("status") or last.get("state") or "").lower() if isinstance(last, dict) else ""
            if status in {"completed"}:
                return last
            if status in {"failed", "error", "cancelled", "canceled"}:
                raise RuntimeError(f"任务失败：{last}")

            time.sleep(poll_interval_s)

    def download_content(self, video_id: str) -> bytes:
        """
        OpenAI 官方：GET /v1/videos/{video_id}/content 返回视频二进制内容。
        """
        resp = self._client.get(f"/v1/videos/{video_id}/content")
        if resp.status_code >= 400:
            self._raise_for_error(resp)
        return resp.content

    def _download_url(self, url: str) -> bytes:
        # 有些 URL 可能是绝对地址（CDN），不一定需要鉴权；为了稳妥加上同一 headers
        with httpx.Client(timeout=120.0, headers={"Authorization": f"Bearer {self._api_key}"}) as c:
            resp = c.get(url)
            if resp.status_code >= 400:
                # 再试一次不带鉴权（有些 CDN 不接受 Authorization）
                resp2 = httpx.get(url, timeout=120.0)
                resp = resp2
            if resp.status_code >= 400:
                raise RuntimeError(f"下载失败 HTTP {resp.status_code}: {url}\n{resp.text[:2000]}")
            return resp.content

    def fetch_video_bytes(self, result_payload: dict[str, Any]) -> bytes:
        # 官方优先：用 id 走 /content
        if isinstance(result_payload, dict) and isinstance(result_payload.get("id"), str) and result_payload["id"]:
            return self.download_content(result_payload["id"])

        # 尝试多种返回格式：url / data[0].url / output[0].url / b64_json
        # 1) 直接 url
        url = result_payload.get("url") if isinstance(result_payload, dict) else None
        if isinstance(url, str) and url:
            return self._download_url(url)

        # 2) data list
        data = result_payload.get("data") if isinstance(result_payload, dict) else None
        if isinstance(data, list) and data:
            item = data[0] if isinstance(data[0], dict) else None
            if isinstance(item, dict):
                if isinstance(item.get("url"), str) and item["url"]:
                    return self._download_url(item["url"])
                if isinstance(item.get("b64_json"), str) and item["b64_json"]:
                    return base64.b64decode(item["b64_json"])

        # 3) output list
        output = result_payload.get("output") if isinstance(result_payload, dict) else None
        if isinstance(output, list) and output:
            item = output[0] if isinstance(output[0], dict) else None
            if isinstance(item, dict):
                if isinstance(item.get("url"), str) and item["url"]:
                    return self._download_url(item["url"])
                if isinstance(item.get("b64_json"), str) and item["b64_json"]:
                    return base64.b64decode(item["b64_json"])

        # 4) nested fields
        for key in ("video_url", "download_url", "result_url"):
            v = result_payload.get(key) if isinstance(result_payload, dict) else None
            if isinstance(v, str) and v:
                return self._download_url(v)

        raise RuntimeError(f"无法从结果中解析视频内容：{result_payload}")


def _safe_filename(name: str) -> str:
    name = re.sub(r"[\\\\/:*?\"<>|]+", "_", name)
    name = re.sub(r"\s+", " ", name).strip()
    return name or "video"

def _make_dropdown_choices(files: list[Path]) -> list[tuple[str, str]]:
    """
    返回 Dropdown choices：[(label, value), ...]
    - label: 展示用（零填充，避免 UI 截断时出现 1 1 1 1 的错觉）
    - value: 实际选中的文件名（例如 '1.txt'）
    """
    out: list[tuple[str, str]] = []
    for p in files:
        try:
            n = int(p.stem)
        except Exception:
            continue
        out.append((f"{n:05d}.txt", p.name))
    return out


def _normalize_segment_filename(segment_file: str) -> str:
    """
    将 UI 里可能出现的 '00001.txt' 归一成实际存在的 '1.txt'。
    """
    s = (segment_file or "").strip()
    m = re.match(r"^0*(\d+)\.txt$", s, flags=re.IGNORECASE)
    if m:
        return f"{int(m.group(1))}.txt"
    return s


def generate_video_from_segment(
    api_key: str,
    segment_file: str,
    model: str,
    duration: int,
    size: str,
    segments_dir: str,
    out_dir: str,
) -> tuple[str, str | None]:
    seg_dir = Path(segments_dir)
    out = Path(out_dir)
    if not seg_dir.exists():
        return f"分段目录不存在：{seg_dir}", None

    try:
        api_key = normalize_openai_api_key(api_key)
    except Exception as e:
        return f"API Key 错误：{e}", None

    segment_file = _normalize_segment_filename(segment_file)
    seg_path = seg_dir / segment_file
    if not seg_path.exists():
        return f"分段文件不存在：{seg_path}", None

    out.mkdir(parents=True, exist_ok=True)

    raw = _read_text(seg_path)
    prompt = extract_sora_prompt_cn(raw)
    if not prompt:
        return "提示词为空，无法提交。", None

    log_lines: list[str] = []
    log_lines.append(f"选择分段：{seg_path.name}")
    log_lines.append(f"模型：{model} | 时长：{duration}s | 尺寸：{size}")
    log_lines.append("已提取提示词（前120字预览）：")
    log_lines.append(prompt[:120] + ("…" if len(prompt) > 120 else ""))
    log_lines.append("-" * 60)

    client = OpenAISoraClient(api_key=api_key)
    try:
        try:
            log_lines.append("提交任务中…")
            task_id = client.submit(prompt=prompt, model=model, duration=duration, size=size)
            log_lines.append(f"任务已提交：id={task_id}")

            log_lines.append("轮询任务状态中…")
            payload = client.poll_until_done(task_id=task_id)
            log_lines.append("任务完成，开始下载视频…")

            video_bytes = client.fetch_video_bytes(payload)
            stem = Path(segment_file).stem
            filename = _safe_filename(f"{stem}_{model}_{int(time.time())}.mp4")
            save_path = out / filename
            save_path.write_bytes(video_bytes)
            log_lines.append(f"已保存：{save_path}")
            return "\n".join(log_lines), str(save_path)
        except Exception as e:
            log_lines.append(f"错误：{e}")
            return "\n".join(log_lines), None
    finally:
        client.close()

def generate_videos_from_segments(
    api_key: str,
    segment_files: list[str],
    model: str,
    duration: int,
    size: str,
    segments_dir: str,
    out_dir: str,
) -> tuple[str, list[str] | None]:
    """
    支持多选分段批量生成。
    返回 (日志, [视频文件路径...])
    """
    if not segment_files:
        return "未选择任何分段文件。", None

    seg_dir = Path(segments_dir)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    log_lines: list[str] = []
    saved: list[str] = []

    try:
        api_key = normalize_openai_api_key(api_key)
    except Exception as e:
        return f"API Key 错误：{e}", None

    try:
        client = OpenAISoraClient(api_key=api_key)
    except Exception as e:
        return f"初始化 OpenAI 客户端失败：{e}", None
    try:
        for idx, segment_file in enumerate(segment_files, start=1):
            segment_file = _normalize_segment_filename(segment_file)
            seg_path = seg_dir / segment_file
            if not seg_path.exists():
                log_lines.append(f"[{idx}/{len(segment_files)}] 跳过：不存在 {segment_file}")
                continue

            raw = _read_text(seg_path)
            prompt = extract_sora_prompt_cn(raw)
            if not prompt:
                log_lines.append(f"[{idx}/{len(segment_files)}] 跳过：提示词为空 {segment_file}")
                continue

            log_lines.append(f"[{idx}/{len(segment_files)}] 开始：{segment_file}")
            log_lines.append(f"模型：{model} | 时长：{duration}s | 尺寸：{size}")
            log_lines.append("提示词预览（前120字）：")
            log_lines.append(prompt[:120] + ("…" if len(prompt) > 120 else ""))

            try:
                task_id = client.submit(prompt=prompt, model=model, duration=duration, size=size)
                log_lines.append(f"任务已提交：id={task_id}")

                payload = client.poll_until_done(task_id=task_id)
                video_bytes = client.fetch_video_bytes(payload)

                stem = Path(segment_file).stem
                filename = _safe_filename(f"{stem}_{model}_{int(time.time())}.mp4")
                save_path = out / filename
                save_path.write_bytes(video_bytes)
                saved.append(str(save_path))
                log_lines.append(f"已保存：{save_path}")
            except Exception as e:
                log_lines.append(f"错误：{e}")
                if _is_billing_hard_limit_error(e):
                    log_lines.append(
                        "检测到 `billing_hard_limit_reached`（账单硬上限已触发）。为避免后续分段全部失败，已停止批量生成。\n"
                        "请到 OpenAI 控制台提高项目预算/充值后重试，或换一个有额度的 API Key。"
                    )
                    break
            finally:
                log_lines.append("-" * 60)

        if not saved:
            return "\n".join(log_lines) if log_lines else "未生成任何视频。", None
        return "\n".join(log_lines), saved
    finally:
        client.close()


def build_ui() -> gr.Blocks:
    def refresh_choices(segments_dir: str) -> tuple[list[tuple[str, str]], list[str]]:
        files = _sorted_segment_files(Path(segments_dir))
        choices = _make_dropdown_choices(files)
        value = [files[0].name] if files else []
        return choices, value

    def preview_segment(segments_dir: str, segment_file: str) -> tuple[str, str]:
        p = Path(segments_dir) / segment_file
        raw = _read_text(p) if p.exists() else ""
        prompt = extract_sora_prompt_cn(raw) if raw else ""
        return raw[:4000], prompt[:4000]

    with gr.Blocks(title="Sora-2 分段视频生成器") as demo:
        gr.Markdown(
            "## Sora-2 分段视频生成器\n"
            "- 选择 `wanzheng/` 下的 `N.txt` 分段\n"
            "- 自动提取其中 `## Sora 主提示词` 的 **中文** 提示词并提交到 OpenAI 官方 Sora-2\n"
            "- 生成完成后保存到 `shipin/` 目录"
        )

        with gr.Row():
            api_key = gr.Textbox(
                label="OpenAI API Key（仅本次会话使用，不会保存）",
                placeholder="sk-...",
                type="password",
            )
            model = gr.Textbox(label="模型", value=DEFAULT_MODEL)

        with gr.Row():
            segments_dir = gr.Textbox(label="分段目录", value=str(DEFAULT_SEGMENTS_DIR))
            out_dir = gr.Textbox(label="输出目录", value=str(DEFAULT_OUT_DIR))

        init_files = _sorted_segment_files(DEFAULT_SEGMENTS_DIR)
        init_choices = _make_dropdown_choices(init_files)
        init_value = [init_files[0].name] if init_files else []

        with gr.Row():
            refresh_btn = gr.Button("刷新分段列表")
            segment_files = gr.Dropdown(
                label="选择分段文件（支持多选）",
                choices=init_choices,
                value=init_value,
                multiselect=True,
                filterable=True,
                interactive=True,
            )

        with gr.Row():
            duration = gr.Dropdown(
                label="时长（秒，OpenAI 官方仅支持 4/8/12）",
                choices=[4, 8, 12],
                value=DEFAULT_SECONDS,
                interactive=False,
            )
            size = gr.Dropdown(
                label="尺寸",
                # OpenAI 官方支持的尺寸
                choices=["720x1280", "1280x720", "1024x1792", "1792x1024"],
                value="720x1280",
            )

        with gr.Row():
            preview_raw = gr.Textbox(label="分段内容预览（前4000字）", lines=12, interactive=False)
            preview_prompt = gr.Textbox(label="提取到的中文提示词（前4000字）", lines=12, interactive=False)

        with gr.Row():
            gen_btn = gr.Button("生成视频", variant="primary")
            log = gr.Textbox(label="日志", lines=16, interactive=False)

        video_files = gr.File(label="生成的视频文件（可下载）", file_count="multiple")

        # Init preview (仅预览第一个选中项)
        if init_value:
            raw0, prompt0 = preview_segment(str(DEFAULT_SEGMENTS_DIR), init_value[0])
            preview_raw.value = raw0
            preview_prompt.value = prompt0

        def _on_refresh(segments_dir_val: str):
            choices, value = refresh_choices(segments_dir_val)
            return gr.update(choices=choices, value=value)

        refresh_btn.click(_on_refresh, inputs=[segments_dir], outputs=[segment_files])

        def _on_select(segments_dir_val: str, seg_files_val: list[str] | None):
            if not seg_files_val:
                return "", ""
            return preview_segment(segments_dir_val, seg_files_val[0])

        segment_files.change(_on_select, inputs=[segments_dir, segment_files], outputs=[preview_raw, preview_prompt])

        gen_btn.click(
            generate_videos_from_segments,
            inputs=[api_key, segment_files, model, duration, size, segments_dir, out_dir],
            outputs=[log, video_files],
        )

    return demo


def main() -> None:
    # 可选：从环境变量读（仍然支持页面粘贴）
    os.environ.get("OPENAI_API_KEY", "")
    demo = build_ui()
    # gradio 6.x 已移除 show_api 参数
    # 端口可能被占用：自动在 7860-7869 里找可用端口
    last_err: Exception | None = None
    for port in range(7860, 7870):
        try:
            demo.launch(server_name="127.0.0.1", server_port=port)
            return
        except OSError as e:
            last_err = e
            continue
    raise RuntimeError(f"无法找到可用端口（7860-7869）：{last_err}")


if __name__ == "__main__":
    main()



