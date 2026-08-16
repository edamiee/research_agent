"""
Condenses a surviving item into a structured finding (design.md §4). Only
called for items classify.classify_item() already marked genuine — no point
spending tokens writing a citable summary of something that's about to be
discarded.
"""

import os

import anthropic

client = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])
MODEL = "claude-sonnet-5"

STACK_COMPONENTS = [
    "ingestion",
    "transform",
    "storage",
    "orchestration",
    "serving",
    "governance",
]

SYSTEM_PROMPT = """You write structured, citable findings for a research pipeline tracking genuine architectural patterns in the data stack (Snowflake, Databricks, dbt, Spark, Qlik, Redshift, MS Fabric, n8n). You'll be given a raw item already confirmed to be a genuine pattern, not marketing.

title: a short, human-facing title (not a restatement of the vendor's own headline — write it the way a data engineer would describe the change to a colleague)
what_changed: 2-3 sentences, factual, no editorializing
why_it_matters: 2-3 sentences — your angle on what this means for pipeline/warehouse design decisions specifically, not a generic "this is important because..."
stack_components: which parts of a typical stack this touches, from the fixed list given

Never invent facts not present in the source text. If the source text is too thin to write a substantive why_it_matters, say so plainly rather than padding."""

SUMMARIZE_TOOL = {
    "name": "summarize_finding",
    "description": "Record the structured finding.",
    "input_schema": {
        "type": "object",
        "properties": {
            "title": {"type": "string"},
            "what_changed": {"type": "string"},
            "why_it_matters": {"type": "string"},
            "stack_components": {
                "type": "array",
                "items": {"type": "string", "enum": STACK_COMPONENTS},
            },
        },
        "required": ["title", "what_changed", "why_it_matters", "stack_components"],
    },
}


def summarize_item(vendor: str, pattern_category: str, title: str | None, content: str) -> dict:
    message = client.messages.create(
        model=MODEL,
        max_tokens=800,
        system=SYSTEM_PROMPT,
        tools=[SUMMARIZE_TOOL],
        tool_choice={"type": "tool", "name": "summarize_finding"},
        messages=[
            {
                "role": "user",
                "content": (
                    f"Vendor: {vendor}\nPattern category: {pattern_category}\n"
                    f"Source title: {title or '(none)'}\n\n{content[:8000]}"
                ),
            }
        ],
    )
    for block in message.content:
        if block.type == "tool_use" and block.name == "summarize_finding":
            return block.input
    raise RuntimeError("summarize_finding: model did not return the forced tool call")
