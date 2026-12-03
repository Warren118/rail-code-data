"""
core/llm_api.py — LLM 调用封装（独立版）

与电商项目完全解耦，只保留实验所需的核心功能：
  async_ask_llm(system, user, ...) → str
"""

import asyncio
import json
import logging
from typing import Optional

from openai import AsyncOpenAI, RateLimitError, APIStatusError, APITimeoutError
import config

logger = logging.getLogger(__name__)

_client    = None
_semaphore = None


def _get_client():
    global _client, _semaphore
    if _client is None:
        _client    = AsyncOpenAI(api_key=config.API_KEY,
                                 base_url=config.LLM_BASE_URL,
                                 max_retries=0)
        _semaphore = asyncio.Semaphore(config.API_CONCURRENCY)
    return _client, _semaphore


async def async_ask_llm(
    system_prompt: str,
    user_prompt:   str,
    expect_json:   bool = False,
    model:         Optional[str] = None,
    max_tokens:    int  = 1024,
) -> str:
    """
    单次 LLM 调用。重试策略：
      - 网络错误 / 超时 / 服务端 5xx：无限重试，等待时间指数增长（上限 120s）
      - 限流 429：无限重试，等待时间指数增长（上限 120s）
      - 401 Unauthorized（余额不足/token失效）：每 60s 重试一次，
        打印醒目提示，等待人工充值，不返回兜底
      - 其他 4xx 客户端错误：最多重试 3 次后抛出，避免无意义循环
    """
    client, sem = _get_client()
    model = model or config.LLM_MODEL

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user",   "content": user_prompt},
    ]
    if expect_json:
        messages[0]["content"] += (
            "\n请严格以 JSON 格式输出，不含任何 Markdown 代码块，"
            "也不含 JSON 以外的文字。"
        )

    attempt       = 0
    client_errors = 0   # 4xx 非401错误计数（最多容忍3次）

    while True:
        attempt += 1
        async with sem:
            try:
                resp = await client.chat.completions.create(
                    model=model,
                    messages=messages,
                    temperature=0.7,
                    max_tokens=max_tokens,
                    response_format={"type": "json_object"} if expect_json else None,
                    timeout=60.0,
                )
                text = resp.choices[0].message.content.strip()
                return text.replace("```json\n", "").replace("\n```", "").strip()

            except RateLimitError as e:
                # 429 限流：指数等待，无限重试
                wait = min(10 * (2 ** min(attempt - 1, 6)), 120)
                logger.warning(f"[限流429] 等待 {wait}s 后重试（第{attempt}次）: {e}")
                await asyncio.sleep(wait)

            except APIStatusError as e:
                status = getattr(e, "status_code", None)

                if status == 401:
                    # 余额不足 / token 失效：每 60s 提示一次，无限等待
                    logger.error(
                        f"\n{'='*60}\n"
                        f"[401 Unauthorized] API token 失效或余额不足！\n"
                        f"请登录 api.gpt.ge 充值或更新 .env 中的 LLM_API_KEY\n"
                        f"充值完成后程序将自动继续，无需重启。\n"
                        f"（每 60s 重试一次）\n"
                        f"{'='*60}"
                    )
                    await asyncio.sleep(60)

                elif status is not None and 500 <= status < 600:
                    # 服务端错误：指数等待，无限重试
                    wait = min(5 * (2 ** min(attempt - 1, 6)), 120)
                    logger.warning(f"[服务端{status}] 等待 {wait}s 后重试（第{attempt}次）")
                    await asyncio.sleep(wait)

                else:
                    # 其他 4xx：最多容忍 3 次
                    client_errors += 1
                    logger.warning(
                        f"[客户端错误{status}] 第{client_errors}次"
                        f"（第{attempt}次总重试）: {e}"
                    )
                    if client_errors >= 3:
                        logger.error(f"客户端错误连续 3 次，放弃本次调用: {e}")
                        return _fallback(expect_json)
                    await asyncio.sleep(5)

            except APITimeoutError:
                # 超时：指数等待，无限重试
                wait = min(5 * (2 ** min(attempt - 1, 6)), 120)
                logger.warning(f"[超时] 等待 {wait}s 后重试（第{attempt}次）")
                await asyncio.sleep(wait)

            except Exception as e:
                # 其他未知错误（网络断开等）：指数等待，无限重试
                wait = min(5 * (2 ** min(attempt - 1, 6)), 120)
                logger.warning(f"[未知错误] 等待 {wait}s 后重试（第{attempt}次）: {e}")
                await asyncio.sleep(wait)


def _fallback(expect_json: bool) -> str:
    """仅在不可恢复的客户端错误时使用，正常情况下不应触达。"""
    logger.error("不可恢复错误，返回兜底内容")
    if expect_json:
        return json.dumps({"error": "api_failure"}, ensure_ascii=False)
    return ""
