#!/usr/bin/env python3
"""
c_ai.py - Sora 2 视频生成独立客户端（支持并发）

Copyright (c) 2014-2026 程序员小玖微信:YOUR_CONTACT TG: your_contact
网站开发定制、脚本定制、反向编程、支付对接等

功能：
  - 通过 NewAPI 兼容平台（如 aiapi.your-site.example.com）调用 Sora 2 视频生成
  - 从 aixinxi.txt 读取配置（第一行: API地址, 第二行: API Key）
  - 支持文生视频、图生视频
  - 支持多任务并发，每个任务独立追踪，绝不串会话
  - 支持命令行 和 模块导入 两种使用方式

使用示例（命令行）：
  # 文生视频
  python c_ai.py --prompt "一只橘猫在阳光下追蝴蝶，慢镜头"

  # 指定模型、时长、尺寸
  python c_ai.py --model sora-2-pro --prompt "描述" --duration 10 --size 1920x1080

  # 用图片作为首帧生成视频
  python c_ai.py --prompt "猫跳起来" --image cat.png --output cat_video.mp4

  # 批量并发生成（每行一个prompt）
  python c_ai.py --batch prompts.txt --output-dir ./videos/ --workers 3

  # 查询已提交任务的状态
  python c_ai.py --query <video_id>

使用示例（模块导入）：
  from c_ai import Sora2Client, load_config

  cfg = load_config()
  client = Sora2Client(cfg["base_url"], cfg["api_key"])

  # 单个任务（阻塞等待完成）
  task = client.generate("日落海滩", output_path="sunset.mp4")
  print(task.status, task.local_path)

  # 并发多个任务
  prompts = ["场景1描述", "场景2描述", "场景3描述"]
  results = client.generate_batch(prompts, output_dir="./out/", max_workers=3)
"""

from __future__ import annotations

import argparse
import base64
import json
import logging
import os
import sys
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

__version__ = "1.0.0"

# ---------------------------------------------------------------------------
# 日志
# ---------------------------------------------------------------------------

log = logging.getLogger("c_ai")

_LOG_FORMAT = "%(asctime)s [%(levelname)s] %(name)s - %(message)s"


def setup_logging(level: int = logging.INFO) -> None:
    logging.basicConfig(level=level, format=_LOG_FORMAT, datefmt="%H:%M:%S")


# ---------------------------------------------------------------------------
# 配置加载
# ---------------------------------------------------------------------------

_DEFAULT_CONFIG_FILE = "aixinxi.txt"


def load_config(config_path: str = _DEFAULT_CONFIG_FILE) -> dict[str, str]:
    """从 aixinxi.txt 加载 API 配置。

    文件格式：
        第一行：API 基础地址（如 https://aiapi.your-site.example.com）
        第二行：API Key（如 YOUR_API_KEY）

    Args:
        config_path: 配置文件路径，默认当前目录下的 aixinxi.txt

    Returns:
        {"base_url": str, "api_key": str}
    """
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(
            f"配置文件不存在: {path.resolve()}\n"
            f"请创建 {_DEFAULT_CONFIG_FILE}，第一行填 API 地址，第二行填 API Key"
        )

    lines = path.read_text(encoding="utf-8").strip().splitlines()
    if len(lines) < 2:
        raise ValueError(
            f"配置文件格式错误: {path}\n"
            f"需要至少两行 —— 第一行: API地址, 第二行: API Key"
        )

    base_url = lines[0].strip().rstrip("/")
    api_key = lines[1].strip()

    if not base_url.startswith("http"):
        raise ValueError(f"API 地址格式错误（需以 http 开头）: {base_url}")
    if not api_key:
        raise ValueError("API Key 为空")

    log.info("配置加载成功: %s  Key: %s...%s", base_url, api_key[:6], api_key[-4:])
    return {"base_url": base_url, "api_key": api_key}


# ---------------------------------------------------------------------------
# 数据模型
# ---------------------------------------------------------------------------


@dataclass
class VideoTask:
    """单个视频生成任务的完整状态。

    通过 local_id (本地 UUID) + remote_id (API 返回的 video_id) 双重标识，
    确保并发场景下不会串会话。
    """

    local_id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    remote_id: str = ""
    prompt: str = ""
    model: str = "sora-2"
    status: str = "pending"
    video_url: str = ""
    local_path: str = ""
    error: str = ""
    created_at: float = field(default_factory=time.time)
    completed_at: float = 0.0
    duration_requested: int = 5
    size: str = "720x1280"
    raw_response: dict = field(default_factory=dict)

    @property
    def is_done(self) -> bool:
        return self.status in ("completed", "failed", "error")

    @property
    def elapsed(self) -> float:
        end = self.completed_at if self.completed_at else time.time()
        return end - self.created_at

    def to_dict(self) -> dict:
        return {
            "local_id": self.local_id,
            "remote_id": self.remote_id,
            "prompt": self.prompt,
            "model": self.model,
            "status": self.status,
            "video_url": self.video_url,
            "local_path": self.local_path,
            "error": self.error,
            "elapsed_seconds": round(self.elapsed, 1),
            "size": self.size,
            "duration_requested": self.duration_requested,
        }

    def __str__(self) -> str:
        return (
            f"[{self.local_id}] status={self.status} "
            f"remote={self.remote_id or 'N/A'} "
            f"elapsed={self.elapsed:.0f}s"
        )


# ---------------------------------------------------------------------------
# HTTP 工具层（纯 stdlib，零外部依赖）
# ---------------------------------------------------------------------------


class _Http:
    """基于 urllib 的轻量 HTTP 客户端，线程安全。"""

    def __init__(self, timeout: int = 120) -> None:
        self._timeout = timeout

    def request(
        self,
        method: str,
        url: str,
        headers: dict | None = None,
        json_body: dict | None = None,
        data: bytes | None = None,
    ) -> dict[str, Any]:
        """发送 HTTP 请求并返回解析后的 JSON。"""
        headers = dict(headers or {})

        body: bytes | None = None
        if json_body is not None:
            body = json.dumps(json_body, ensure_ascii=False).encode("utf-8")
            headers.setdefault("Content-Type", "application/json")
        elif data is not None:
            body = data

        req = Request(url, data=body, headers=headers, method=method.upper())

        try:
            with urlopen(req, timeout=self._timeout) as resp:
                resp_body = resp.read()
                if resp_body:
                    return json.loads(resp_body)
                return {}
        except HTTPError as e:
            err_body = ""
            try:
                err_body = e.read().decode("utf-8", errors="replace")
            except Exception:
                pass
            raise RuntimeError(
                f"HTTP {e.code} {method.upper()} {url}\n{err_body[:1000]}"
            ) from e
        except URLError as e:
            raise RuntimeError(f"网络错误: {e.reason} → {url}") from e

    def get(self, url: str, headers: dict | None = None) -> dict:
        return self.request("GET", url, headers=headers)

    def post(self, url: str, headers: dict | None = None,
             json_body: dict | None = None) -> dict:
        return self.request("POST", url, headers=headers, json_body=json_body)

    def download(self, url: str, save_path: Path,
                 headers: dict | None = None) -> Path:
        """下载文件到本地。"""
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)

        req = Request(url, headers=dict(headers or {}))
        try:
            with urlopen(req, timeout=self._timeout) as resp:
                save_path.write_bytes(resp.read())
        except HTTPError as e:
            raise RuntimeError(f"下载失败: HTTP {e.code} → {url}") from e

        log.debug("已下载: %s (%.1f MB)", save_path, save_path.stat().st_size / 1e6)
        return save_path


# ---------------------------------------------------------------------------
# Sora 2 客户端
# ---------------------------------------------------------------------------


class Sora2Client:
    """线程安全的 Sora 2 视频生成客户端。

    并发安全原理：
      - 每次 submit() 调用产生独立的 VideoTask（含唯一 local_id）
      - API 返回唯一的 remote_id (video_id)
      - poll() 用 remote_id 查询特定任务，不会拿到别人的结果
      - 无共享可变状态，多线程/多进程天然隔离

    Args:
        base_url: NewAPI 兼容平台地址（如 https://aiapi.your-site.example.com）
        api_key:  平台 API Key
        poll_interval: 轮询间隔秒数（默认 10 秒）
        poll_timeout:  轮询超时秒数（默认 600 秒）
        http_timeout:  单次 HTTP 请求超时秒数（默认 120 秒）
    """

    # NewAPI / OpenAI 平台可能使用不同的端点路径，按优先级尝试
    _SUBMIT_ENDPOINTS = [
        "/v1/videos/generations",   # OpenAI 官方 / 多数 NewAPI 平台
        "/v1/video/generations",    # 部分 NewAPI 变体
        "/v1/videos",               # 旧版 / 直连 OpenAI
    ]

    def __init__(
        self,
        base_url: str,
        api_key: str,
        poll_interval: int = 10,
        poll_timeout: int = 600,
        http_timeout: int = 120,
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._api_key = api_key
        self._poll_interval = poll_interval
        self._poll_timeout = poll_timeout
        self._http = _Http(timeout=http_timeout)
        self._discovered_endpoint: str | None = None  # 缓存探测到的可用端点

    @property
    def _auth_headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self._api_key}"}

    # ----- 核心三步流程 -----

    def submit(
        self,
        prompt: str,
        model: str = "sora-2",
        duration: int = 5,
        size: str = "720x1280",
        image_path: str | None = None,
        n: int = 1,
    ) -> VideoTask:
        """步骤1: 提交视频生成任务（非阻塞）。

        Args:
            prompt:     视频描述文本
            model:      模型名称（sora-2 / sora-2-pro 等）
            duration:   视频时长（秒）
            size:       视频尺寸（如 720x1280）
            image_path: 可选，用图片作为视频首帧
            n:          生成数量

        Returns:
            VideoTask 对象（status="submitted"，含 remote_id）
        """
        task = VideoTask(
            prompt=prompt,
            model=model,
            duration_requested=duration,
            size=size,
        )

        # 构建两种请求格式（不同平台可能需要不同格式）
        # 格式A: OpenAI 官方格式 —— prompt 在顶层
        payload_a: dict[str, Any] = {
            "model": model,
            "prompt": prompt,
            "n": n,
        }
        # 格式B: 旧版/部分平台 —— prompt 嵌套在 input 里
        payload_b: dict[str, Any] = {
            "model": model,
            "input": {"type": "text", "text": prompt},
            "n": n,
        }

        for p in (payload_a, payload_b):
            if size:
                p["size"] = size
            if duration:
                p["duration"] = duration

        # 图生视频：把图片 base64 编码放进请求
        if image_path:
            img_data = Path(image_path).read_bytes()
            suffix = Path(image_path).suffix.lower().lstrip(".")
            mime = {"png": "image/png", "jpg": "image/jpeg",
                    "jpeg": "image/jpeg", "webp": "image/webp"}.get(suffix, "image/png")
            b64 = base64.b64encode(img_data).decode("ascii")
            payload_a["image"] = f"data:{mime};base64,{b64}"
            payload_b["image"] = f"data:{mime};base64,{b64}"

        log.info("[%s] 提交任务: model=%s, prompt=%.40s...", task.local_id, model, prompt)

        # 自动探测可用端点 —— 如果已探测到则直接使用，否则逐个尝试
        resp = None
        last_error = ""

        if self._discovered_endpoint:
            endpoints_to_try = [self._discovered_endpoint]
        else:
            endpoints_to_try = list(self._SUBMIT_ENDPOINTS)

        for endpoint in endpoints_to_try:
            url = f"{self._base_url}{endpoint}"
            # 每个端点尝试两种请求格式
            for label, payload in [("标准格式", payload_a), ("兼容格式", payload_b)]:
                try:
                    log.debug("[%s] 尝试: %s (%s)", task.local_id, endpoint, label)
                    resp = self._http.post(url, headers=self._auth_headers, json_body=payload)
                    # 成功了，缓存这个端点供后续使用
                    self._discovered_endpoint = endpoint
                    log.info("[%s] 端点探测成功: %s (%s)", task.local_id, endpoint, label)
                    break
                except RuntimeError as e:
                    last_error = str(e)
                    log.debug("[%s] %s (%s) 失败: %s", task.local_id, endpoint, label, e)
                    continue
            if resp is not None:
                break

        if resp is None:
            task.status = "error"
            task.error = f"所有端点均失败，最后错误: {last_error}"
            log.error("[%s] 提交失败: %s", task.local_id, task.error)
            return task

        # 解析 remote_id（兼容不同响应格式）
        task.remote_id = (
            resp.get("id")
            or resp.get("task_id")
            or resp.get("video_id")
            or resp.get("data", {}).get("id", "")
            or ""
        )
        task.status = "submitted"
        task.raw_response = resp

        if not task.remote_id:
            task.status = "error"
            task.error = f"API 未返回视频 ID，原始响应: {json.dumps(resp, ensure_ascii=False)[:500]}"
            log.error("[%s] %s", task.local_id, task.error)
        else:
            log.info("[%s] 任务已提交: remote_id=%s", task.local_id, task.remote_id)

        return task

    def poll(self, task: VideoTask) -> VideoTask:
        """步骤2-单次: 查询一次任务状态。

        Args:
            task: 已提交的 VideoTask

        Returns:
            更新后的 VideoTask
        """
        if not task.remote_id:
            return task

        # 轮询端点与提交端点对应
        # /v1/videos/generations → /v1/videos/generations/{id}
        # /v1/video/generations  → /v1/video/generations/{id}
        # /v1/videos             → /v1/videos/{id}
        base_endpoint = self._discovered_endpoint or "/v1/videos/generations"
        url = f"{self._base_url}{base_endpoint}/{task.remote_id}"

        try:
            resp = self._http.get(url, headers=self._auth_headers)
        except RuntimeError as e:
            log.warning("[%s] 轮询异常 (%s): %s", task.local_id, url, e)
            return task

        task.raw_response = resp

        # 解析状态（兼容多种返回格式）
        status = (
            resp.get("status")
            or resp.get("state")
            or resp.get("data", {}).get("status", "")
            or "unknown"
        ).lower()

        # 标准化状态值
        if status in ("completed", "succeeded", "success", "done"):
            task.status = "completed"
            task.completed_at = time.time()
            task.video_url = self._extract_video_url(resp)
            log.info("[%s] 生成完成! (%.0fs)", task.local_id, task.elapsed)
        elif status in ("failed", "error", "cancelled"):
            task.status = "failed"
            task.completed_at = time.time()
            task.error = (
                resp.get("error", {}).get("message", "")
                or resp.get("error", "")
                or resp.get("message", "")
                or "未知错误"
            )
            if isinstance(task.error, dict):
                task.error = json.dumps(task.error, ensure_ascii=False)
            log.error("[%s] 生成失败: %s", task.local_id, task.error)
        else:
            task.status = "processing"
            log.debug("[%s] 处理中... (status=%s, %.0fs)", task.local_id, status, task.elapsed)

        return task

    def wait_for_completion(
        self,
        task: VideoTask,
        progress_cb: Callable[[VideoTask], None] | None = None,
    ) -> VideoTask:
        """步骤2-循环: 轮询等待任务完成或超时。

        Args:
            task:        已提交的 VideoTask
            progress_cb: 可选进度回调函数

        Returns:
            最终状态的 VideoTask
        """
        if task.is_done:
            return task

        deadline = time.time() + self._poll_timeout
        attempt = 0

        while time.time() < deadline:
            time.sleep(self._poll_interval)
            attempt += 1
            task = self.poll(task)

            if progress_cb:
                progress_cb(task)

            if task.is_done:
                return task

            log.info(
                "[%s] 等待中... 第%d次轮询, 已耗时%.0fs",
                task.local_id, attempt, task.elapsed,
            )

        task.status = "failed"
        task.error = f"轮询超时 ({self._poll_timeout}s)"
        task.completed_at = time.time()
        log.error("[%s] %s", task.local_id, task.error)
        return task

    def download(self, task: VideoTask, output_path: str | None = None) -> VideoTask:
        """步骤3: 下载生成的视频文件。

        Args:
            task:        已完成的 VideoTask（需有 video_url）
            output_path: 保存路径（为空则自动命名）

        Returns:
            更新 local_path 后的 VideoTask
        """
        if task.status != "completed" or not task.video_url:
            log.warning("[%s] 跳过下载: status=%s, url=%s",
                        task.local_id, task.status, bool(task.video_url))
            return task

        if not output_path:
            output_path = f"video_{task.local_id}.mp4"

        save_path = Path(output_path)
        log.info("[%s] 下载视频: %s → %s", task.local_id, task.video_url[:80], save_path)

        try:
            self._http.download(task.video_url, save_path)
            task.local_path = str(save_path)
            log.info(
                "[%s] 下载完成: %s (%.1f MB)",
                task.local_id, save_path, save_path.stat().st_size / 1e6,
            )
        except RuntimeError as e:
            task.error = f"下载失败: {e}"
            log.error("[%s] %s", task.local_id, task.error)

        return task

    # ----- 一键调用（提交+等待+下载） -----

    def generate(
        self,
        prompt: str,
        model: str = "sora-2",
        duration: int = 5,
        size: str = "720x1280",
        image_path: str | None = None,
        output_path: str | None = None,
        progress_cb: Callable[[VideoTask], None] | None = None,
    ) -> VideoTask:
        """一键生成视频（阻塞式：提交 → 等待 → 下载）。

        这是最常用的接口。内部串联 submit → wait → download 三步。

        Args:
            prompt:      视频描述
            model:       模型名称
            duration:    视频时长（秒）
            size:        视频尺寸
            image_path:  可选首帧图片路径
            output_path: 视频保存路径
            progress_cb: 进度回调

        Returns:
            最终状态的 VideoTask
        """
        task = self.submit(prompt, model=model, duration=duration,
                           size=size, image_path=image_path)
        if task.is_done:
            return task

        task = self.wait_for_completion(task, progress_cb=progress_cb)
        if task.status == "completed":
            task = self.download(task, output_path=output_path)

        return task

    # ----- 并发批量生成 -----

    def generate_batch(
        self,
        prompts: list[str | dict],
        model: str = "sora-2",
        duration: int = 5,
        size: str = "720x1280",
        output_dir: str = "./videos",
        max_workers: int = 3,
        progress_cb: Callable[[VideoTask], None] | None = None,
    ) -> list[VideoTask]:
        """并发批量生成视频。

        每个任务在独立线程中运行，通过 local_id + remote_id 双重隔离，
        绝不会出现"串会话"问题。

        Args:
            prompts:     提示词列表。可以是字符串，也可以是
                         {"prompt": ..., "model": ..., "duration": ...} 字典
            model:       默认模型（单独字典里可覆盖）
            duration:    默认时长
            size:        默认尺寸
            output_dir:  视频输出目录
            max_workers: 最大并发线程数
            progress_cb: 进度回调

        Returns:
            VideoTask 列表（顺序与 prompts 对应）
        """
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        total = len(prompts)
        results: list[VideoTask | None] = [None] * total
        lock = threading.Lock()
        completed_count = 0

        def _worker(idx: int, item: str | dict) -> None:
            nonlocal completed_count

            if isinstance(item, dict):
                p = item.get("prompt", "")
                m = item.get("model", model)
                d = item.get("duration", duration)
                s = item.get("size", size)
                img = item.get("image_path")
            else:
                p, m, d, s, img = str(item), model, duration, size, None

            out_path = str(Path(output_dir) / f"video_{idx:04d}.mp4")

            task = self.generate(
                prompt=p, model=m, duration=d, size=s,
                image_path=img, output_path=out_path,
                progress_cb=progress_cb,
            )
            results[idx] = task

            with lock:
                completed_count += 1
                log.info("批量进度: %d/%d 完成", completed_count, total)

        log.info("启动批量生成: %d 个任务, 最大并发=%d", total, max_workers)

        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = {
                executor.submit(_worker, i, item): i
                for i, item in enumerate(prompts)
            }
            for future in as_completed(futures):
                idx = futures[future]
                try:
                    future.result()
                except Exception as e:
                    log.error("任务 %d 异常: %s", idx, e)
                    if results[idx] is None:
                        t = VideoTask(prompt=str(prompts[idx]), status="error", error=str(e))
                        t.completed_at = time.time()
                        results[idx] = t

        return [r for r in results if r is not None]

    # ----- 内部工具方法 -----

    @staticmethod
    def _extract_video_url(resp: dict) -> str:
        """从 API 响应中提取视频下载 URL（兼容多种格式）。"""
        # 格式1: {"output": [{"url": "..."}]}
        output = resp.get("output")
        if isinstance(output, list) and output:
            url = output[0].get("url", "")
            if url:
                return url

        # 格式2: {"output": {"url": "..."}}
        if isinstance(output, dict):
            url = output.get("url", "")
            if url:
                return url

        # 格式3: {"data": [{"url": "..."}]}
        data = resp.get("data")
        if isinstance(data, list) and data:
            url = data[0].get("url", "")
            if url:
                return url

        # 格式4: {"video_url": "..."}
        url = resp.get("video_url", "") or resp.get("url", "")
        if url:
            return url

        # 格式5: {"data": {"video": {"url": "..."}}}
        if isinstance(data, dict):
            url = data.get("video", {}).get("url", "")
            if url:
                return url

        log.warning("无法从响应中提取视频URL: %s", json.dumps(resp, ensure_ascii=False)[:500])
        return ""

    def query_task(self, video_id: str) -> dict:
        """直接用 video_id 查询任务状态（供外部诊断用）。"""
        base_endpoint = self._discovered_endpoint or "/v1/videos/generations"
        url = f"{self._base_url}{base_endpoint}/{video_id}"
        return self._http.get(url, headers=self._auth_headers)


# ---------------------------------------------------------------------------
# CLI 命令行入口
# ---------------------------------------------------------------------------


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="c_ai",
        description="Sora 2 视频生成客户端 —— 支持并发，不串会话",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "示例:\n"
            "  python c_ai.py --prompt \"日落海滩的冲浪者\"\n"
            "  python c_ai.py --model sora-2-pro --prompt \"描述\" --duration 10\n"
            "  python c_ai.py --prompt \"猫\" --image cat.png -o cat.mp4\n"
            "  python c_ai.py --batch prompts.txt --output-dir ./vids/ --workers 3\n"
            "  python c_ai.py --query vid_abc123\n"
        ),
    )

    p.add_argument("--config", default=_DEFAULT_CONFIG_FILE,
                   help=f"配置文件路径 (默认: {_DEFAULT_CONFIG_FILE})")
    p.add_argument("--model", "-m", default="sora-2",
                   help="模型名称 (默认: sora-2)")
    p.add_argument("--prompt", "-p", default=None,
                   help="视频描述文本")
    p.add_argument("--image", "-i", default=None,
                   help="首帧图片路径（图生视频）")
    p.add_argument("--duration", "-d", type=int, default=5,
                   help="视频时长/秒 (默认: 5)")
    p.add_argument("--size", "-s", default="720x1280",
                   help="视频尺寸 (默认: 720x1280 竖屏)")
    p.add_argument("--output", "-o", default=None,
                   help="输出文件路径 (默认: video_<id>.mp4)")
    p.add_argument("--batch", "-b", default=None,
                   help="批量模式: 包含多行 prompt 的文本文件路径")
    p.add_argument("--output-dir", default="./videos",
                   help="批量模式输出目录 (默认: ./videos)")
    p.add_argument("--workers", "-w", type=int, default=3,
                   help="批量模式并发数 (默认: 3)")
    p.add_argument("--query", "-q", default=None,
                   help="查询已有任务状态 (传入 video_id)")
    p.add_argument("--poll-interval", type=int, default=10,
                   help="轮询间隔/秒 (默认: 10)")
    p.add_argument("--poll-timeout", type=int, default=600,
                   help="轮询超时/秒 (默认: 600)")
    p.add_argument("--verbose", "-v", action="store_true",
                   help="显示调试日志")
    p.add_argument("--version", action="version", version=f"c_ai {__version__}")

    return p


def main() -> None:
    parser = _build_parser()
    args = parser.parse_args()

    setup_logging(logging.DEBUG if args.verbose else logging.INFO)

    # 加载配置
    try:
        cfg = load_config(args.config)
    except (FileNotFoundError, ValueError) as e:
        print(f"[错误] {e}", file=sys.stderr)
        sys.exit(1)

    client = Sora2Client(
        base_url=cfg["base_url"],
        api_key=cfg["api_key"],
        poll_interval=args.poll_interval,
        poll_timeout=args.poll_timeout,
    )

    # --- 模式1: 查询已有任务 ---
    if args.query:
        print(f"查询任务: {args.query}")
        try:
            result = client.query_task(args.query)
            print(json.dumps(result, indent=2, ensure_ascii=False))
        except RuntimeError as e:
            print(f"[错误] {e}", file=sys.stderr)
            sys.exit(1)
        return

    # --- 模式2: 批量并发生成 ---
    if args.batch:
        batch_path = Path(args.batch)
        if not batch_path.exists():
            print(f"[错误] 批量文件不存在: {batch_path}", file=sys.stderr)
            sys.exit(1)

        prompts = [
            line.strip()
            for line in batch_path.read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.strip().startswith("#")
        ]
        if not prompts:
            print("[错误] 批量文件中没有有效的 prompt", file=sys.stderr)
            sys.exit(1)

        print(f"批量生成: {len(prompts)} 个视频, 并发={args.workers}")
        print(f"模型: {args.model} | 时长: {args.duration}s | 尺寸: {args.size}")
        print(f"输出目录: {args.output_dir}")
        print("-" * 60)

        results = client.generate_batch(
            prompts=prompts,
            model=args.model,
            duration=args.duration,
            size=args.size,
            output_dir=args.output_dir,
            max_workers=args.workers,
        )

        # 打印结果汇总
        print("\n" + "=" * 60)
        print("批量生成结果汇总")
        print("=" * 60)
        success = sum(1 for t in results if t.status == "completed")
        for t in results:
            flag = "OK" if t.status == "completed" else "FAIL"
            print(f"  [{flag}] {t.local_id} | {t.prompt[:30]}... → {t.local_path or t.error}")
        print(f"\n成功: {success}/{len(results)}")
        return

    # --- 模式3: 单个视频生成 ---
    if not args.prompt:
        parser.print_help()
        print("\n[提示] 请通过 --prompt 提供视频描述，或用 --batch 批量生成")
        sys.exit(1)

    print(f"模型: {args.model} | 时长: {args.duration}s | 尺寸: {args.size}")
    if args.image:
        print(f"首帧图片: {args.image}")
    print(f"Prompt: {args.prompt}")
    print("-" * 60)

    def _progress(task: VideoTask) -> None:
        print(f"  → {task.status} (已等待 {task.elapsed:.0f}s)")

    task = client.generate(
        prompt=args.prompt,
        model=args.model,
        duration=args.duration,
        size=args.size,
        image_path=args.image,
        output_path=args.output,
        progress_cb=_progress,
    )

    print("\n" + "=" * 60)
    if task.status == "completed":
        print(f"生成成功!")
        print(f"  视频文件: {task.local_path}")
        print(f"  视频URL:  {task.video_url}")
        print(f"  耗时:     {task.elapsed:.1f}s")
    else:
        print(f"生成失败: {task.error}")
        print(f"  状态: {task.status}")
        if task.raw_response:
            print(f"  原始响应: {json.dumps(task.raw_response, ensure_ascii=False)[:500]}")
        sys.exit(1)


if __name__ == "__main__":
    main()


