"""Pluggable upstream LLM clients (deterministic mock & OpenAI-compatible HTTP proxy)."""

from app.upstream.client import UpstreamClient, create_upstream_client

__all__ = ["UpstreamClient", "create_upstream_client"]
