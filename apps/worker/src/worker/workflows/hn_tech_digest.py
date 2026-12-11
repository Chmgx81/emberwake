"""One-shot HackerNews tech digest: filter, summarize, voice, and email it.

Triggered manually by the user (never scheduled). Runs on-behalf-of the
triggering user so the Gmail connector sends from their own account.
"""

import asyncio
import base64
import html
import json
from typing import Any

import pydantic
from mistralai import workflows
from mistralai.workflows import Depends
from mistralai.workflows.plugins.mistralai import (
    ChatCompletionRequest,
    SystemMessage,
    UserMessage,
    chat_parse_to_model,
    mistralai_chat_complete,
)
from mistralai.workflows.plugins.mistralai.connectors import (
    ToolCallClient,
    connector,
    uses_connectors,
)

gmail_connector = connector("gmail")

HN_API_BASE = "https://hacker-news.firebaseio.com/v0"
TTS_MODEL = "voxtral-mini-tts-3-0"
DEFAULT_VOICE_ID = "gb_jane_neutral"
MAX_DIGEST_STORIES = 12

CATEGORIES = [
    "Cybersecurity",
    "AI & Agent Security",
    "Startups & Funding",
    "Careers: Jobs, Internships, Gigs & Hackathons",
    "Developer Tools & Open Source",
    "Industry & Big Tech",
]


class HnDigestInput(pydantic.BaseModel):
    recipient: str = "rootmaze0x@gmail.com"
    max_items: int = 30
    voice_id: str = DEFAULT_VOICE_ID
    model: str = "mistral-large-latest"


class DigestStory(pydantic.BaseModel):
    category: str
    headline: str
    url: str
    source: str
    summary: str


class Digest(pydantic.BaseModel):
    stories: list[DigestStory]


class HnDigestResult(pydantic.BaseModel):
    recipient: str
    subject: str
    story_count: int
    categories: list[str]
    audio_filename: str
    audio_bytes: int
    message_id: str | None


@workflows.activity(name="fetch-hn-front-page")
async def fetch_hn_front_page(max_items: int) -> list[dict[str, Any]]:
    import httpx

    async with httpx.AsyncClient(timeout=30.0, follow_redirects=True) as client:
        response = await client.get(f"{HN_API_BASE}/frontpage.json")
        response.raise_for_status()
        ids: list[int] = response.json()[:max_items]

        semaphore = asyncio.Semaphore(8)

        async def get_item(item_id: int) -> dict[str, Any] | None:
            async with semaphore:
                item_response = await client.get(f"{HN_API_BASE}/item/{item_id}.json")
                item_response.raise_for_status()
                return item_response.json()

        items = await asyncio.gather(*(get_item(item_id) for item_id in ids))

    return [
        item
        for item in items
        if item
        and item.get("type") in {"story", "job"}
        and not item.get("deleted")
        and not item.get("dead")
        and item.get("title")
    ]


def _item_listing(items: list[dict[str, Any]]) -> str:
    lines = []
    for item in items:
        url = item.get("url") or f"https://news.ycombinator.com/item?id={item['id']}"
        text = (item.get("text") or "")[:400].replace("\n", " ")
        lines.append(
            f"- id={item['id']} | type={item.get('type')} | by={item.get('by')} | "
            f"score={item.get('score')} | comments={item.get('descendants')} | "
            f"title={item.get('title')} | url={url} | text={text}"
        )
    return "\n".join(lines)


@workflows.activity(name="build-tech-digest")
async def build_tech_digest(items: list[dict[str, Any]], model: str) -> Digest:
    listing = _item_listing(items)
    request = ChatCompletionRequest(
        model=model,
        messages=[
            SystemMessage(
                content=(
                    "You are an editor producing a tech-industry news digest from Hacker News "
                    "front-page items. The reader is a solo Nigerian student who wants to become "
                    "an AI/agent security engineer, so prioritize what helps that goal: "
                    "cybersecurity, AI and agent security, startup/funding news, developer tools, "
                    "industry moves, and career opportunities (jobs, internships, gigs, "
                    "hackathons), especially remote-friendly ones."
                )
            ),
            UserMessage(
                content=(
                    "Classify and select the most relevant TECH INDUSTRY stories from this "
                    "Hacker News front-page listing. Exclude personal blogs, pure opinion essays, "
                    "politics, off-topic items, and generic Ask HN chatter that is not about jobs, "
                    "hiring, gigs, internships, or hackathons.\n\n"
                    "Rules:\n"
                    f"- Pick at most {MAX_DIGEST_STORIES} stories.\n"
                    f"- Each story's category must be exactly one of: {', '.join(CATEGORIES)}.\n"
                    "- headline: the story title, lightly cleaned up.\n"
                    "- url: the item's URL (use the news.ycombinator.com item link when there is "
                    "no external URL).\n"
                    "- source: the site domain for external links, or 'Hacker News' for self posts.\n"
                    "- summary: 1-2 sentences on what happened and why it matters for someone "
                    "aiming at AI/agent security engineering; for career items, say what the role "
                    "or event is and whether it is remote-friendly.\n\n"
                    f"Listing:\n{listing}"
                )
            ),
        ],
    )
    return await chat_parse_to_model(Digest, request)


@workflows.activity(name="write-podcast-script")
async def write_podcast_script(digest: Digest, model: str) -> str:
    stories_text = "\n".join(
        f"[{story.category}] {story.headline} — {story.summary}"
        for story in digest.stories
    )
    request = ChatCompletionRequest(
        model=model,
        messages=[
            SystemMessage(
                content=(
                    "You write a short podcast-style audio briefing. Output ONLY the spoken "
                    "script: plain text, no markdown, no headings, no URLs read aloud, no bullet "
                    "symbols. Target 200-260 words, which is roughly 1 to 2 minutes at a natural "
                    "pace. Start with a one-line intro, then cover the top headlines grouped by "
                    "theme with smooth transitions, and end with a one-line outro. Keep it "
                    "conversational and energetic, as if talking to a student commuting to class."
                )
            ),
            UserMessage(
                content=f"Write the audio script for today's tech digest:\n\n{stories_text}"
            ),
        ],
    )
    response = await mistralai_chat_complete(request)
    content = response.choices[0].message.content
    return content if isinstance(content, str) else str(content)


@workflows.activity(name="synthesize-podcast-audio")
async def synthesize_podcast_audio(script: str, voice_id: str) -> str:
    from mistralai.workflows.plugins.mistralai import get_mistral_client

    client = get_mistral_client()
    response = await client.audio.speech.complete_async(
        model=TTS_MODEL,
        input=script,
        voice_id=voice_id,
        response_format="mp3",
    )
    return response.audio_data


def _render_bodies(digest: Digest, date_label: str) -> tuple[str, str]:
    intro_plain = (
        "Top tech-industry stories from the Hacker News front page, curated for your path "
        "into AI/agent security. A 1-2 minute audio briefing is attached."
    )
    intro_html = (
        "<p>Top tech-industry stories from the Hacker News front page, curated for your path "
        "into AI/agent security. A 1-2 minute audio briefing is attached.</p>"
    )
    plain_lines = [f"HN Tech Digest — {date_label}", "", intro_plain, ""]
    html_parts = [f"<h2>HN Tech Digest — {html.escape(date_label)}</h2>", intro_html]
    by_category: dict[str, list[DigestStory]] = {}
    for story in digest.stories:
        by_category.setdefault(story.category, []).append(story)
    for category in CATEGORIES:
        stories = by_category.get(category)
        if not stories:
            continue
        plain_lines.append(f"## {category}")
        html_parts.append(f"<h3>{html.escape(category)}</h3><ul>")
        for story in stories:
            plain_lines.append(
                f"- {story.headline} ({story.source})\n  {story.summary}\n  {story.url}"
            )
            html_parts.append(
                "<li>"
                f'<a href="{html.escape(story.url, quote=True)}">{html.escape(story.headline)}</a> '
                f"<em>({html.escape(story.source)})</em><br>{html.escape(story.summary)}"
                "</li>"
            )
        plain_lines.append("")
        html_parts.append("</ul>")
    plain_lines.append("Source: Hacker News front page. Triggered manually.")
    html_parts.append(
        "<p><small>Source: Hacker News front page. Triggered manually.</small></p>"
    )
    return "\n".join(plain_lines), "".join(html_parts)


@workflows.activity(name="send-digest-email", retry_policy_max_attempts=1)
async def send_digest_email(
    recipient: str,
    subject: str,
    body: str,
    html_body: str,
    audio_b64: str,
    audio_filename: str,
    gmail: ToolCallClient = Depends(gmail_connector),
) -> dict[str, Any]:
    result = await gmail.call_tool(
        tool_name="send_email",
        arguments={
            "to": [recipient],
            "subject": subject,
            "body": body,
            "htmlBody": html_body,
            "attachments": [
                {
                    "filename": audio_filename,
                    "mimeType": "audio/mpeg",
                    "content": audio_b64,
                }
            ],
        },
    )
    text = result["content"][0]["text"]
    return json.loads(text) if text else {}


@workflows.workflow.define(
    name="hn-tech-digest",
    on_behalf_of=True,
    workflow_display_name="HN Tech Digest",
    workflow_description=(
        "One-shot digest of the Hacker News front page filtered to tech-industry news "
        "(cybersecurity, AI/agent security, startups, careers, hackathons), emailed to you "
        "with a 1-2 minute audio briefing attached."
    ),
)
@uses_connectors(gmail_connector)
class HnTechDigestWorkflow:
    @workflows.workflow.entrypoint
    async def run(self, input: HnDigestInput) -> HnDigestResult:
        items = await fetch_hn_front_page(input.max_items)
        digest = await build_tech_digest(items, input.model)
        script = await write_podcast_script(digest, input.model)
        audio_b64 = await synthesize_podcast_audio(script, input.voice_id)

        date_label = workflows.workflow.now().strftime("%Y-%m-%d")
        subject = f"Your HN Tech Digest — {date_label}"
        body, html_body = _render_bodies(digest, date_label)
        audio_filename = f"hn-tech-digest-{date_label}.mp3"

        sent = await send_digest_email(
            input.recipient, subject, body, html_body, audio_b64, audio_filename
        )

        categories = sorted({story.category for story in digest.stories})
        return HnDigestResult(
            recipient=input.recipient,
            subject=subject,
            story_count=len(digest.stories),
            categories=categories,
            audio_filename=audio_filename,
            audio_bytes=len(base64.b64decode(audio_b64)),
            message_id=sent.get("id"),
        )
