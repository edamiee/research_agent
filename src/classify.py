"""
The genuine-pattern-vs-marketing gate (design.md §3). One Claude call per
new raw item, forced through a tool call so the output is always valid
structured data — no delimited-text parsing needed here, unlike the site's
own agent-drafted posts, since nothing in this step involves web-search
citations (the one thing that made plain-text parsing necessary over there;
see agent-draft.ts's comment).

vendor comes from the source row, not from the model — classification only
has to decide whether the item is genuine and which pattern_category it
falls into.
"""

import os

import anthropic

client = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])
MODEL = "claude-sonnet-5"

PATTERN_CATEGORIES = [
    "incremental_modeling",
    "semantic_layer",
    "orchestration",
    "cost_optimization",
    "storage_format",
    "query_engine",
    "governance",
    "other",
]

SYSTEM_PROMPT = """You classify raw items from vendor changelogs, engineering blogs, and release notes for a research pipeline that tracks genuine architectural patterns in the data stack — NOT a general AI/tech news bot.

Reject (is_genuine_pattern: false) anything whose primary content is:
- a pricing, GA, or availability announcement
- a customer case study or success story
- an award, partnership, or funding announcement
- a UI/cosmetic change with no architectural substance

Keep (is_genuine_pattern: true) anything that describes:
- how something actually works internally (incremental modeling, semantic layer design, orchestration strategy, cost optimization technique, storage format, query engine behavior, governance approach)
- a benchmark methodology or real performance trade-off
- a migration/design trade-off with technical substance
- a deprecation or breaking change that changes how people should build

A vendor's own marketing language wrapped around a real technical change should still be kept — judge the substance, not the tone. When genuinely uncertain, prefer keeping with lower confidence over discarding — a human reviews every item before anything goes live."""

CLASSIFY_TOOL = {
    "name": "classify_item",
    "description": "Record the classification verdict for this item.",
    "input_schema": {
        "type": "object",
        "properties": {
            "is_genuine_pattern": {"type": "boolean"},
            "confidence": {"type": "number", "minimum": 0, "maximum": 1},
            "pattern_category": {"type": "string", "enum": PATTERN_CATEGORIES},
        },
        "required": ["is_genuine_pattern", "confidence", "pattern_category"],
    },
}


def classify_item(vendor: str, title: str | None, content: str) -> dict:
    message = client.messages.create(
        model=MODEL,
        max_tokens=300,
        system=SYSTEM_PROMPT,
        tools=[CLASSIFY_TOOL],
        tool_choice={"type": "tool", "name": "classify_item"},
        messages=[
            {
                "role": "user",
                "content": f"Vendor: {vendor}\nTitle: {title or '(none)'}\n\n{content[:6000]}",
            }
        ],
    )
    for block in message.content:
        if block.type == "tool_use" and block.name == "classify_item":
            return block.input
    raise RuntimeError("classify_item: model did not return the forced tool call")
