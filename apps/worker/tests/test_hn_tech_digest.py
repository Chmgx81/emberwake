"""End-to-end test of the hn-tech-digest workflow with all external effects stubbed."""

import asyncio
import base64
from datetime import timedelta
from typing import Any

import pytest
from mistralai.workflows.testing import create_test_worker
from worker.workflows import hn_tech_digest as mod

WORKFLOW_EXECUTION_TIMEOUT = timedelta(seconds=10)

FAKE_ITEMS = [
    {
        "id": 1,
        "type": "story",
        "by": "sec researcher",
        "score": 300,
        "descendants": 120,
        "title": "Critical zero-day in popular AI agent framework patched",
        "url": "https://example.com/zero-day",
    },
    {
        "id": 2,
        "type": "story",
        "by": "founder",
        "score": 250,
        "descendants": 80,
        "title": "AI security startup raises $40M Series A",
        "url": "https://example.com/series-a",
    },
    {
        "id": 3,
        "type": "story",
        "by": "someone",
        "score": 90,
        "descendants": 40,
        "title": "My personal blog post about my morning routine",
    },
    {
        "id": 4,
        "type": "story",
        "by": "recruiter",
        "score": 150,
        "descendants": 200,
        "title": "Ask HN: Who is hiring? (remote AI security roles)",
    },
]

FAKE_DIGEST = mod.Digest(
    stories=[
        mod.DigestStory(
            category="AI & Agent Security",
            headline="Critical zero-day in popular AI agent framework patched",
            url="https://example.com/zero-day",
            source="example.com",
            summary="A critical zero-day in a popular agent framework was patched; read the advisory.",
        ),
        mod.DigestStory(
            category="Startups & Funding",
            headline="AI security startup raises $40M Series A",
            url="https://example.com/series-a",
            source="example.com",
            summary="An AI security startup raised a $40M Series A to expand its platform.",
        ),
        mod.DigestStory(
            category="Careers: Jobs, Internships, Gigs & Hackathons",
            headline="Ask HN: Who is hiring? (remote AI security roles)",
            url="https://news.ycombinator.com/item?id=4",
            source="Hacker News",
            summary="Monthly hiring thread with remote-friendly AI security roles.",
        ),
    ]
)

FAKE_SCRIPT = (
    "Hey, here is your Hacker News tech digest. First up, a critical zero-day in a popular "
    "AI agent framework was patched. Then, an AI security startup raised forty million dollars. "
    "And in careers, the monthly who is hiring thread is full of remote AI security roles. "
    "That is your digest, see you next time."
)

FAKE_AUDIO_B64 = base64.b64encode(b"fake-mp3-audio-bytes").decode()


@mod.workflows.activity(name="fetch-hn-front-page")
async def stub_fetch_hn_front_page(max_items: int) -> list[dict[str, Any]]:
    assert max_items == 30
    return FAKE_ITEMS


@mod.workflows.activity(name="build-tech-digest")
async def stub_build_tech_digest(items: list[dict[str, Any]], model: str) -> mod.Digest:
    assert any("personal blog" in (item.get("title") or "") for item in items)
    return FAKE_DIGEST


@mod.workflows.activity(name="write-podcast-script")
async def stub_write_podcast_script(digest: mod.Digest, model: str) -> str:
    assert digest == FAKE_DIGEST
    return FAKE_SCRIPT


@mod.workflows.activity(name="synthesize-podcast-audio")
async def stub_synthesize_podcast_audio(script: str, voice_id: str) -> str:
    assert script == FAKE_SCRIPT
    assert voice_id == mod.DEFAULT_VOICE_ID
    return FAKE_AUDIO_B64


@mod.workflows.activity(name="send-digest-email")
async def stub_send_digest_email(
    recipient: str,
    subject: str,
    body: str,
    html_body: str,
    audio_b64: str,
    audio_filename: str,
) -> dict[str, Any]:
    assert recipient == "rootmaze0x@gmail.com"
    assert subject.startswith("Your HN Tech Digest — ")
    assert "AI & Agent Security" in body
    assert "<h3>Startups &amp; Funding</h3>" in html_body or "Startups" in html_body
    assert audio_b64 == FAKE_AUDIO_B64
    assert audio_filename.startswith("hn-tech-digest-") and audio_filename.endswith(
        ".mp3"
    )
    return {"id": "msg-123", "threadId": "thread-1"}


@pytest.fixture
def stubbed_activities(monkeypatch: pytest.MonkeyPatch) -> list:
    monkeypatch.setattr(mod, "fetch_hn_front_page", stub_fetch_hn_front_page)
    monkeypatch.setattr(mod, "build_tech_digest", stub_build_tech_digest)
    monkeypatch.setattr(mod, "write_podcast_script", stub_write_podcast_script)
    monkeypatch.setattr(mod, "synthesize_podcast_audio", stub_synthesize_podcast_audio)
    monkeypatch.setattr(mod, "send_digest_email", stub_send_digest_email)
    return [
        stub_fetch_hn_front_page,
        stub_build_tech_digest,
        stub_write_podcast_script,
        stub_synthesize_podcast_audio,
        stub_send_digest_email,
    ]


async def test_hn_tech_digest_end_to_end(temporal_env, stubbed_activities) -> None:
    async with create_test_worker(
        temporal_env,
        workflows=[mod.HnTechDigestWorkflow],
        activities=stubbed_activities,
    ):
        handle = await temporal_env.client.start_workflow(
            "hn-tech-digest",
            {"recipient": "rootmaze0x@gmail.com"},
            id="test-hn-tech-digest",
            task_queue="test-task-queue",
            execution_timeout=WORKFLOW_EXECUTION_TIMEOUT,
        )
        result = await asyncio.wait_for(handle.result(), timeout=15)
        assert result["recipient"] == "rootmaze0x@gmail.com"
        assert result["story_count"] == 3
        assert result["categories"] == sorted(
            {
                "AI & Agent Security",
                "Startups & Funding",
                "Careers: Jobs, Internships, Gigs & Hackathons",
            }
        )
        assert result["audio_bytes"] == len(b"fake-mp3-audio-bytes")
        assert result["audio_filename"].endswith(".mp3")
        assert result["message_id"] == "msg-123"
