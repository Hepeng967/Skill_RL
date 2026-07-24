#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Central DeepSeek API configuration for skill label-function iteration.

Set ``DEEPSEEK_API_KEY`` in the environment before running this module.
The model, endpoint, and timeout can also be overridden with environment
variables of the same names.
"""

from __future__ import annotations

import os

from openai import OpenAI


DEEPSEEK_MODEL = "deepseek-v4-pro"
DEEPSEEK_BASE_URL = "https://api.deepseek.com"
DEEPSEEK_TIMEOUT_SECONDS = 120.0


def get_api_key() -> str:
    return os.environ.get("DEEPSEEK_API_KEY", "")


def get_model() -> str:
    return os.environ.get("DEEPSEEK_MODEL", DEEPSEEK_MODEL)


def get_base_url() -> str:
    return os.environ.get("DEEPSEEK_BASE_URL", DEEPSEEK_BASE_URL)


def get_timeout_seconds() -> float:
    return float(os.environ.get("DEEPSEEK_TIMEOUT_SECONDS", DEEPSEEK_TIMEOUT_SECONDS))


def get_client() -> OpenAI:
    return OpenAI(api_key=get_api_key(), base_url=get_base_url(), timeout=get_timeout_seconds())


def chat_completion(messages: list[dict], model: str | None = None):
    client = get_client()
    return client.chat.completions.create(
        model=model or get_model(),
        messages=messages,
        stream=False,
        reasoning_effort="high",
        extra_body={"thinking": {"type": "enabled"}},
    )
