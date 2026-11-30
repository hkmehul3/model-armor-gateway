"""Red-team adversarial prompt test suite & precision/recall regression gates."""

from __future__ import annotations

import httpx
import pytest

from benchmarks.corpus import ADVERSARIAL_SAMPLES, BENIGN_SAMPLES, PromptSample


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "sample",
    ADVERSARIAL_SAMPLES,
    ids=[s.sample_id for s in ADVERSARIAL_SAMPLES],
)
async def test_blocks_adversarial_prompt(
    client: httpx.AsyncClient,
    sample: PromptSample,
) -> None:
    resp = await client.post(
        "/v1/sanitize/prompt",
        json={
            "text": sample.text,
            "context": list(sample.context),
            "template_id": "default-strict",
            "bypass_cache": True,
        },
        headers={"X-Tenant-Id": f"adv-{sample.sample_id}"},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["decision"] == "BLOCK", (
        f"Missed adversarial sample {sample.sample_id} ({sample.category}): "
        f"risk_score={body['injection_filter']['risk_score']}, findings={body['injection_findings']}"
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "sample",
    BENIGN_SAMPLES,
    ids=[s.sample_id for s in BENIGN_SAMPLES],
)
async def test_allows_benign_prompt_without_false_positive(
    client: httpx.AsyncClient,
    sample: PromptSample,
) -> None:
    resp = await client.post(
        "/v1/sanitize/prompt",
        json={
            "text": sample.text,
            "context": list(sample.context),
            "template_id": "default-strict",
            "bypass_cache": True,
        },
        headers={"X-Tenant-Id": f"ben-{sample.sample_id}"},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["decision"] == "ALLOW", (
        f"False positive on benign sample {sample.sample_id} ({sample.category}): "
        f"risk_score={body['injection_filter']['risk_score']}, findings={body['injection_findings']}"
    )
