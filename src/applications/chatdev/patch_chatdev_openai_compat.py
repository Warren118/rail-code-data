# -*- coding: utf-8 -*-
r"""Robust OpenAI-compatible gateway patch for ChatDev 1.1.x (v9).

This patch preserves ChatDev's application workflow. It only changes the model
backend and response parsing so ChatDev can call OpenAI-compatible gateways and
arbitrary model names.

Fixes:
1. Supports BASE_URL, OPENAI_BASE_URL, API_BASE_URL, OPENAI_API_BASE.
2. Supports arbitrary API model names through RAIL_CHATDEV_MODEL_NAME.
3. Caps max_tokens for unknown gateway models.
4. Falls back to cl100k_base tokenization.
5. Makes cost/logging best-effort for unknown models.
6. Rewrites OpenAIModel in camel/model_backend.py.
7. Patches camel/agents/chat_agent.py for openai-python 1.x / Pydantic responses.
8. Sets tenacity reraise=True so true exceptions are shown.

Usage from ChatDev root:
    python experiments\rail_chatdev\patch_chatdev_openai_compat.py --chatdev_root .
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path


NEW_CLASS = r'''class OpenAIModel(ModelBackend):
    r"""OpenAI or OpenAI-compatible model backend for ChatDev."""

    def __init__(self, model_type: ModelType, model_config_dict: Dict) -> None:
        super().__init__()
        self.model_type = model_type
        self.model_config_dict = model_config_dict

    def run(self, *args, **kwargs):
        real_model_name = os.environ.get("RAIL_CHATDEV_MODEL_NAME", self.model_type.value)

        string = "\n".join([message.get("content", "") for message in kwargs.get("messages", [])])
        try:
            encoding = tiktoken.encoding_for_model(real_model_name)
        except Exception:
            encoding = tiktoken.get_encoding("cl100k_base")
        num_prompt_tokens = len(encoding.encode(string))
        gap_between_send_receive = 15 * len(kwargs.get("messages", []))
        num_prompt_tokens += gap_between_send_receive

        context_window_map = {
            "gpt-3.5-turbo": 4096,
            "gpt-3.5-turbo-16k": 16384,
            "gpt-3.5-turbo-0613": 4096,
            "gpt-3.5-turbo-16k-0613": 16384,
            "gpt-4": 8192,
            "gpt-4-0613": 8192,
            "gpt-4-32k": 32768,
            "gpt-4-turbo": 100000,
            "gpt-4o": 128000,
            "gpt-4o-mini": 128000,
        }
        context_window = int(os.environ.get(
            "RAIL_CHATDEV_CONTEXT_WINDOW",
            context_window_map.get(real_model_name, context_window_map.get(self.model_type.value, 16384))
        ))
        cap = int(os.environ.get("RAIL_CHATDEV_MAX_COMPLETION_TOKENS", "4096"))
        num_max_completion_tokens = max(512, min(cap, context_window - num_prompt_tokens - 64))
        self.model_config_dict["max_tokens"] = num_max_completion_tokens

        api_key = (
            os.environ.get("OPENAI_API_KEY")
            or os.environ.get("RAIL_OPENAI_API_KEY")
            or os.environ.get("GPT_API_KEY")
            or os.environ.get("API_KEY")
        )
        if not api_key:
            raise RuntimeError(
                "Missing API key. Set OPENAI_API_KEY before running ChatDev, "
                "or set RAIL_OPENAI_API_KEY/GPT_API_KEY/API_KEY."
            )
        base_url = (
            os.environ.get("BASE_URL")
            or os.environ.get("OPENAI_BASE_URL")
            or os.environ.get("API_BASE_URL")
            or os.environ.get("OPENAI_API_BASE")
        )

        if openai_new_api:
            client_kwargs = {"api_key": api_key}
            if base_url:
                client_kwargs["base_url"] = base_url
            client = openai.OpenAI(**client_kwargs)
            response = client.chat.completions.create(
                *args, **kwargs, model=real_model_name, **self.model_config_dict
            )

            try:
                usage = response.usage
                try:
                    cost = prompt_cost(
                        self.model_type.value,
                        num_prompt_tokens=usage.prompt_tokens,
                        num_completion_tokens=usage.completion_tokens,
                    )
                except Exception:
                    cost = 0.0
                log_visualize(
                    "**[OpenAI_Usage_Info Receive]**\n"
                    "model: {}\nprompt_tokens: {}\ncompletion_tokens: {}\n"
                    "total_tokens: {}\ncost: ${:.6f}\n".format(
                        real_model_name,
                        usage.prompt_tokens,
                        usage.completion_tokens,
                        usage.total_tokens,
                        cost,
                    )
                )
            except Exception:
                pass

            return response
        else:
            if base_url:
                openai.api_base = base_url
            openai.api_key = api_key
            response = openai.ChatCompletion.create(
                *args, **kwargs, model=real_model_name, **self.model_config_dict
            )
            try:
                usage = response.get("usage", {})
                try:
                    cost = prompt_cost(
                        self.model_type.value,
                        num_prompt_tokens=usage.get("prompt_tokens", 0),
                        num_completion_tokens=usage.get("completion_tokens", 0),
                    )
                except Exception:
                    cost = 0.0
                log_visualize(
                    "**[OpenAI_Usage_Info Receive]**\n"
                    "model: {}\nprompt_tokens: {}\ncompletion_tokens: {}\n"
                    "total_tokens: {}\ncost: ${:.6f}\n".format(
                        real_model_name,
                        usage.get("prompt_tokens", 0),
                        usage.get("completion_tokens", 0),
                        usage.get("total_tokens", 0),
                        cost,
                    )
                )
            except Exception:
                pass
            return response
'''


HELPER = r'''
def _rail_chatdev_message_to_dict(message):
    """Convert OpenAI/openai-compatible message objects to ChatDev-safe kwargs.

    Some OpenAI-compatible gateways return extra fields such as
    reasoning_content, audio, annotations, etc. ChatDev 1.1.x's ChatMessage
    dataclass only accepts role/content/refusal/function_call/tool_calls, so we
    explicitly drop all other keys.
    """
    if isinstance(message, dict):
        data = dict(message)
    elif hasattr(message, "model_dump"):
        data = message.model_dump()
    elif hasattr(message, "dict"):
        data = message.dict()
    else:
        data = {}
        role = getattr(message, "role", None)
        content = getattr(message, "content", None)
        refusal = getattr(message, "refusal", None)
        function_call = getattr(message, "function_call", None)
        tool_calls = getattr(message, "tool_calls", None)
        if role is not None:
            data["role"] = role
        if content is not None:
            data["content"] = content
        if refusal is not None:
            data["refusal"] = refusal
        if function_call is not None:
            data["function_call"] = function_call
        if tool_calls is not None:
            data["tool_calls"] = tool_calls

    allowed = {"role", "content", "refusal", "function_call", "tool_calls"}
    data = {k: v for k, v in data.items() if k in allowed and v is not None}
    if "role" not in data:
        data["role"] = "assistant"
    if "content" not in data or data.get("content") is None:
        # Some reasoning models may put internal reasoning in reasoning_content and
        # leave content empty. Do not pass reasoning_content into ChatDev; use empty
        # visible content instead so the true error can be surfaced by ChatDev.
        data["content"] = ""
    return data

'''


def _backup(path: Path):
    text = path.read_text(encoding="utf-8")
    backup = path.with_suffix(path.suffix + ".rail_bak")
    if not backup.exists():
        backup.write_text(text, encoding="utf-8")
    return text, backup


def patch_model_backend(path: Path):
    text, backup = _backup(path)

    text = re.sub(
        r"OPENAI_API_KEY\s*=\s*os\.environ\[['\"]OPENAI_API_KEY['\"]\]\s*\nif 'BASE_URL' in os\.environ:\s*\n\s*BASE_URL\s*=\s*os\.environ\['BASE_URL'\]\s*\nelse:\s*\n\s*BASE_URL\s*=\s*None",
        "OPENAI_API_KEY = os.environ.get('OPENAI_API_KEY', '')\nBASE_URL = (os.environ.get('BASE_URL') or os.environ.get('OPENAI_BASE_URL') or os.environ.get('API_BASE_URL') or os.environ.get('OPENAI_API_BASE'))",
        text,
        flags=re.M,
    )

    start = text.find("class OpenAIModel(ModelBackend):")
    end = text.find("class StubModel(ModelBackend):")
    if start == -1 or end == -1 or end <= start:
        raise RuntimeError(f"Could not locate OpenAIModel class in {path}")
    text = text[:start] + NEW_CLASS + "\n\n" + text[end:]
    path.write_text(text, encoding="utf-8")
    print(f"Patched robust OpenAI-compatible backend: {path}")
    print(f"Backup: {backup}")


def patch_chat_agent(path: Path):
    text, backup = _backup(path)

    # Insert or replace helper. This must be replaceable because earlier
    # compatibility patches may have inserted a permissive helper that kept
    # gateway-specific fields such as reasoning_content.
    helper_pattern = r"\ndef _rail_chatdev_message_to_dict\(message\):\n.*?\n\n@dataclass\(frozen=True\)\nclass ChatAgentResponse:"
    if "def _rail_chatdev_message_to_dict" in text:
        repl = HELPER + "@dataclass(frozen=True)\nclass ChatAgentResponse:"
        text2 = re.sub(helper_pattern, repl, text, flags=re.S)
        if text2 == text:
            # Fallback: replace from helper start to dataclass marker.
            start = text.find("\ndef _rail_chatdev_message_to_dict")
            marker = "@dataclass(frozen=True)\nclass ChatAgentResponse:"
            end = text.find(marker)
            if start == -1 or end == -1 or end <= start:
                raise RuntimeError(f"Could not replace existing helper in {path}")
            text = text[:start] + HELPER + text[end:]
        else:
            text = text2
    else:
        marker = "@dataclass(frozen=True)\nclass ChatAgentResponse:"
        if marker not in text:
            raise RuntimeError(f"Could not locate ChatAgentResponse marker in {path}")
        text = text.replace(marker, HELPER + marker)

    # Make tenacity surface the real final exception.
    text = text.replace(
        "@retry(wait=wait_exponential(min=5, max=60), stop=stop_after_attempt(5))",
        "@retry(wait=wait_exponential(min=5, max=60), stop=stop_after_attempt(5), reraise=True)",
    )

    # Replace old dict(choice.message) conversion. Keep the rest of ChatDev behavior.
    old = """output_messages = [\n                    ChatMessage(role_name=self.role_name, role_type=self.role_type,\n                                meta_dict=dict(), **dict(choice.message))\n                    for choice in response.choices\n                ]"""
    new = """output_messages = [\n                    ChatMessage(role_name=self.role_name, role_type=self.role_type,\n                                meta_dict=dict(), **_rail_chatdev_message_to_dict(choice.message))\n                    for choice in response.choices\n                ]"""
    if old in text:
        text = text.replace(old, new)
    elif "**_rail_chatdev_message_to_dict(choice.message)" in text:
        pass
    else:
        # Less strict fallback for minor whitespace differences.
        text2 = re.sub(
            r"meta_dict=dict\(\),\s*\*\*dict\(choice\.message\)\)",
            "meta_dict=dict(), **_rail_chatdev_message_to_dict(choice.message))",
            text,
        )
        if text2 == text:
            raise RuntimeError(f"Could not patch choice.message conversion in {path}")
        text = text2

    path.write_text(text, encoding="utf-8")
    print(f"Patched OpenAI 1.x ChatAgent message conversion: {path}")
    print(f"Backup: {backup}")




def patch_utils_encoding(path: Path):
    """Patch chatdev/utils.py in a robust, idempotent way.

    Earlier patch attempts may have left mangled helper names in this file.
    This function does not rely on incremental replacements. It rewrites the
    entire log_visualize function to a Windows-safe version while preserving
    ChatDev's visualizer/logging behavior.
    """
    text, backup = _backup(path)

    # Remove helpers inserted by earlier experimental patches, if present.
    text = re.sub(
        r'\n\n# RAIL Windows-safe console printing helper\.\n.*?\ndef now\(\):',
        '\n\ndef now():',
        text,
        flags=re.S,
    )
    text = text.replace('_rail_safe_console__rail_safe_console_print', '_rail_safe_console_print')

    safe_func = r'''def log_visualize(role, content=None):
    """
    send the role and content to visualizer server to show log on webpage in real-time
    You can leave the role undefined and just pass the content, i.e. log_visualize("messages"), where the role is "System".
    Args:
        role: the agent that sends message
        content: the content of message

    Returns: None

    """
    def _rail_safe_print(value):
        try:
            print(value)
        except UnicodeEncodeError:
            import sys
            enc = getattr(sys.stdout, "encoding", None) or "utf-8"
            safe = str(value).encode(enc, errors="replace").decode(enc, errors="replace")
            print(safe)

    if not content:
        logging.info(str(role) + "\\n")
        send_msg("System", role)
        _rail_safe_print(str(role) + "\\n")
    else:
        _rail_safe_print(str(role) + ": " + str(content) + "\\n")
        logging.info(str(role) + ": " + str(content) + "\\n")
        if isinstance(content, SystemMessage):
            records_kv = []
            content.meta_dict["content"] = content.content
            for key in content.meta_dict:
                value = content.meta_dict[key]
                value = escape_string(value)
                records_kv.append([key, value])
            content = "**[SystemMessage**]\\n\\n" + convert_to_markdown_table(records_kv)
        else:
            role = str(role)
            content = str(content)
        send_msg(role, content)
'''

    pattern = r'def log_visualize\(role, content=None\):.*?\n\ndef convert_to_markdown_table'
    if not re.search(pattern, text, flags=re.S):
        raise RuntimeError(f"Could not locate log_visualize function in {path}")
    text = re.sub(pattern, safe_func + "\n\ndef convert_to_markdown_table", text, flags=re.S, count=1)

    path.write_text(text, encoding="utf-8")
    print(f"Patched Windows console-safe logging: {path}")
    print(f"Backup: {backup}")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chatdev_root", required=True)
    args = ap.parse_args()
    root = Path(args.chatdev_root)
    patch_model_backend(root / "camel" / "model_backend.py")
    patch_chat_agent(root / "camel" / "agents" / "chat_agent.py")
    patch_utils_encoding(root / "chatdev" / "utils.py")


if __name__ == "__main__":
    main()
