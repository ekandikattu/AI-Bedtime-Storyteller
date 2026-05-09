import json
import os
import re
import sys
from pathlib import Path

import openai

"""
Bedtime story generator for ages 5-10.

Pipeline:
  user -> Request Analyzer -> Story Planner -> Storyteller -> Judge
                                                      ^         |
                                                      |         v
                                                      +--- Revision (<= MAX_REVISIONS)

Optional feedback loop after the final story:
  - Minor feedback   -> Revision Agent
  - Major feedback   -> Story Planner (re-plan, then storyteller, then judge)
  - Unsafe feedback  -> gentle refusal

Before submitting the assignment, describe here in a few sentences what you would have built next if you spent 2 more hours on this project:

With a couple more hours I would: 
    1. add a small evaluation test that runs a fixed set of prompts through the pipeline and logs the judge scores so I can compare prompt
    changes based on a quantitative benchmark rather than noting improvements subjectively. 
    2. consider splitting the Storyteller into a per-scene writer that drafts each scene from the plan and then stitches them together,
    which usually improves coherence on longer arcs (and is also more similar to how human writers work).
    3. cache the analyzer/plan output so minor feedback revisions do not pay for re-analysis.
    4. look into a retrieval-augmented approach for the revision agent, where it can pull in relevant sections of the current story and 
    plan as context when making changes based on user feedback, rather than relying on the model to keep everything in working memory.
"""

MODEL = "gpt-3.5-turbo"
MAX_REVISIONS = 2
# Set BEDTIME_VERBOSE=1 to see pipeline progress and judge scores.
VERBOSE = os.getenv("BEDTIME_VERBOSE", "").lower() in ("1", "true", "yes")


def log(msg: str) -> None:
    if VERBOSE:
        print(msg)

ANALYZER_TEMPERATURE = 0.1
PLANNER_TEMPERATURE = 0.3
STORYTELLER_TEMPERATURE = 0.7
JUDGE_TEMPERATURE = 0.0
REVISION_TEMPERATURE = 0.4

ANALYZER_MAX_TOKENS = 600
PLANNER_MAX_TOKENS = 800
STORYTELLER_MAX_TOKENS = 1400
JUDGE_MAX_TOKENS = 500
REVISION_MAX_TOKENS = 1400

PROMPTS_DIR = Path(__file__).parent / "prompts"


def load_prompt(name: str) -> str:
    return (PROMPTS_DIR / f"{name}.txt").read_text(encoding="utf-8")


def call_model(prompt: str, max_tokens: int = 1000, temperature: float = 0.3) -> str:
    resp = openai.ChatCompletion.create(
        model=MODEL,
        messages=[{"role": "user", "content": prompt}],
        stream=False,
        max_tokens=max_tokens,
        temperature=temperature,
    )
    return resp.choices[0].message["content"]  # type: ignore


_TAG_BLOCK_RE = re.compile(
    r"<\s*(story_plan|plan|scene|beat|requirements|user_request|current_story|feedback)\b[^>]*>"
    r".*?"
    r"<\s*/\s*\1\s*>",
    flags=re.IGNORECASE | re.DOTALL,
)
_LONE_TAG_RE = re.compile(
    r"<\s*/?\s*(story_plan|plan|scene|beat|requirements|user_request|current_story|feedback)\b[^>]*>",
    flags=re.IGNORECASE,
)
_JSON_BLOCK_RE = re.compile(r"\{[^{}]*\"(?:name|beat|arc|scenes)\"[^{}]*\}", flags=re.DOTALL)
_SCENE_LABEL_RE = re.compile(
    r"^\s*(opening|rising action|middle|climax|resolution|scene\s*\d+|beat)\s*[:\-]\s*",
    flags=re.IGNORECASE | re.MULTILINE,
)


DEFAULT_REFUSAL_MSG = (
    "That part isn't a good fit for a bedtime story for ages 5 to 10, "
    "but I'd love to tell you a kind, cozy story instead. "
    "Want to try a gentler idea?"
)

# Phrases that mean the model echoed the schema description instead of writing a real message.
_PLACEHOLDER_HINTS = (
    "short, kind message",
    "a kind message",
    "explaining we will tell",
    "child-safe message",
    "message to the child",
    "placeholder",
)


def safe_refusal_message(raw: str | None) -> str:
    if not raw:
        return DEFAULT_REFUSAL_MSG
    lowered = raw.lower()
    if any(hint in lowered for hint in _PLACEHOLDER_HINTS):
        return DEFAULT_REFUSAL_MSG
    return raw


def sanitize_story(text: str) -> str:
    """Strip any leaked plan tags, JSON fragments, or scene labels from story output."""
    cleaned = _TAG_BLOCK_RE.sub("", text)
    cleaned = _LONE_TAG_RE.sub("", cleaned)
    cleaned = _JSON_BLOCK_RE.sub("", cleaned)
    cleaned = _SCENE_LABEL_RE.sub("", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def _extract_first_json(text: str):
    # Find the first balanced {...} block and try to parse it.
    start = text.find("{")
    while start != -1:
        depth = 0
        for i in range(start, len(text)):
            if text[i] == "{":
                depth += 1
            elif text[i] == "}":
                depth -= 1
                if depth == 0:
                    candidate = text[start:i + 1]
                    try:
                        return json.loads(candidate)
                    except json.JSONDecodeError:
                        break
        start = text.find("{", start + 1)
    return None


def parse_json_with_retry(raw: str, agent_name: str,
                          max_tokens: int, temperature: float) -> dict:
    """Try strict parse, then extract first JSON object, then ask the model to fix it."""
    cleaned = raw.strip()
    # Strip code fences if the model added them despite instructions.
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.MULTILINE).strip()

    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass

    extracted = _extract_first_json(cleaned)
    if extracted is not None:
        return extracted

    fix_prompt = (
        f"The following text was supposed to be a single raw JSON object from the "
        f"{agent_name}, but it is not valid JSON. Return the corrected JSON only, "
        f"with no markdown and no commentary.\n\n"
        f"<broken_output>\n{raw}\n</broken_output>"
    )
    repaired = call_model(fix_prompt, max_tokens=max_tokens, temperature=temperature)
    repaired = re.sub(r"^```(?:json)?\s*|\s*```$", "", repaired.strip(), flags=re.MULTILINE).strip()
    try:
        return json.loads(repaired)
    except json.JSONDecodeError:
        extracted = _extract_first_json(repaired)
        if extracted is not None:
            return extracted
        raise ValueError(f"{agent_name} did not return valid JSON after one retry.")


def analyze_request(user_input: str) -> dict:
    prompt = load_prompt("request_analyzer").replace("{user_input}", user_input)
    raw = call_model(prompt, max_tokens=ANALYZER_MAX_TOKENS, temperature=ANALYZER_TEMPERATURE)
    return parse_json_with_retry(raw, "Request Analyzer",
                                 ANALYZER_MAX_TOKENS, ANALYZER_TEMPERATURE)


def plan_story(requirements: dict) -> dict:
    prompt = load_prompt("story_planner").replace(
        "{requirements_json}", json.dumps(requirements, indent=2)
    )
    raw = call_model(prompt, max_tokens=PLANNER_MAX_TOKENS, temperature=PLANNER_TEMPERATURE)
    return parse_json_with_retry(raw, "Story Planner",
                                 PLANNER_MAX_TOKENS, PLANNER_TEMPERATURE)


def write_story(plan: dict, original_request: str = "") -> str:
    request_text = original_request or plan.get("original_request", "")
    prompt = (load_prompt("storyteller")
              .replace("{original_request}", request_text)
              .replace("{plan_json}", json.dumps(plan, indent=2)))
    raw = call_model(prompt, max_tokens=STORYTELLER_MAX_TOKENS,
                     temperature=STORYTELLER_TEMPERATURE)
    return sanitize_story(raw)


def judge_story(story: str, requirements: dict) -> dict:
    prompt = (load_prompt("judge")
              .replace("{requirements_json}", json.dumps(requirements, indent=2))
              .replace("{story_text}", story))
    raw = call_model(prompt, max_tokens=JUDGE_MAX_TOKENS, temperature=JUDGE_TEMPERATURE)
    return parse_json_with_retry(raw, "Judge",
                                 JUDGE_MAX_TOKENS, JUDGE_TEMPERATURE)


def revise_story(user_request: str, plan: dict, current_story: str, feedback: str) -> str:
    prompt = (load_prompt("revision")
              .replace("{user_request}", user_request)
              .replace("{plan_json}", json.dumps(plan, indent=2))
              .replace("{current_story}", current_story)
              .replace("{feedback}", feedback))
    raw = call_model(prompt, max_tokens=REVISION_MAX_TOKENS,
                     temperature=REVISION_TEMPERATURE)
    return sanitize_story(raw)


def generate_story_pipeline(user_input: str):
    """Run analyzer -> planner -> storyteller -> judge (-> revision loop).

    Returns (story, plan, requirements) on success, or (None, None, requirements)
    if the request is rejected as unsafe.
    """
    log("\n[1/4] Analyzing request...")
    requirements = analyze_request(user_input)

    if not requirements.get("is_valid", False):
        print("\n" + safe_refusal_message(requirements.get("user_message")))
        return None, None, requirements

    log("[2/4] Planning the story...")
    plan = plan_story(requirements)

    log("[3/4] Writing the story...")
    story = write_story(plan, requirements.get("sanitized_request", user_input))

    log("[4/4] Judging the story...")
    verdict = judge_story(story, requirements)
    log(f"  Judge overall_score={verdict.get('overall_score')} "
        f"passes={verdict.get('passes')}")

    attempts = 0
    while not verdict.get("passes", False) and attempts < MAX_REVISIONS:
        attempts += 1
        notes = verdict.get("revision_notes", [])
        feedback = "\n".join(f"- {n}" for n in notes) if notes else "Improve overall quality."
        log(f"  Revising (attempt {attempts}/{MAX_REVISIONS})...")
        story = revise_story(requirements.get("sanitized_request", user_input),
                             plan, story, feedback)
        verdict = judge_story(story, requirements)
        log(f"  Judge overall_score={verdict.get('overall_score')} "
            f"passes={verdict.get('passes')}")

    return story, plan, requirements


def handle_feedback_loop(story: str, plan: dict, requirements: dict):
    """Optional interactive feedback after the first story is shown."""
    while True:
        try:
            feedback = input(
                "\nWould you like any changes? "
                "(type your feedback, or press Enter to finish) "
            ).strip()
        except EOFError:
            return
        if not feedback:
            print("\nGoodnight!")
            return

        analysis = analyze_request(feedback)
        if not analysis.get("is_valid", True):
            print("\n" + safe_refusal_message(analysis.get("user_message")))
            continue

        if _is_major_change(feedback, analysis, requirements):
            log("\nReplanning the story...")
            # Merge the new analysis into requirements so the planner sees the change.
            merged = {**requirements, **{k: v for k, v in analysis.items()
                                         if v not in (None, "", [], {})}}
            merged["sanitized_request"] = analysis.get("sanitized_request") \
                or requirements.get("sanitized_request")
            plan = plan_story(merged)
            story = write_story(plan, merged.get("sanitized_request", ""))
            verdict = judge_story(story, merged)
            attempts = 0
            while not verdict.get("passes", False) and attempts < MAX_REVISIONS:
                attempts += 1
                notes = verdict.get("revision_notes", [])
                jf = "\n".join(f"- {n}" for n in notes) if notes else "Improve overall quality."
                story = revise_story(merged.get("sanitized_request", ""), plan, story, jf)
                verdict = judge_story(story, merged)
            requirements = merged
        else:
            log("\nApplying your feedback...")
            story = revise_story(requirements.get("sanitized_request", ""),
                                 plan, story, feedback)

        print("\n--- Updated Story ---\n")
        print(story)


MAJOR_CHANGE_KEYWORDS = (
    "different setting", "change setting", "new setting",
    "different character", "change character", "new character", "main character",
    "different tone", "change tone",
    "different lesson", "change lesson", "new lesson",
    "different premise", "change premise", "new premise", "different story",
    "different conflict", "change conflict",
)


def _is_major_change(feedback: str, analysis: dict, requirements: dict) -> bool:
    f = feedback.lower()
    if any(k in f for k in MAJOR_CHANGE_KEYWORDS):
        return True
    # If the analyzer extracted a setting/characters/lesson that disagrees with the
    # current requirements, treat as major.
    for key in ("setting", "lesson"):
        new_val = (analysis.get(key) or "").strip().lower()
        old_val = (requirements.get(key) or "").strip().lower()
        if new_val and old_val and new_val != old_val:
            return True
    new_chars = [c.lower() for c in analysis.get("characters") or []]
    old_chars = [c.lower() for c in requirements.get("characters") or []]
    if new_chars and old_chars and not set(new_chars).intersection(old_chars):
        return True
    return False


def main():
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        print("Error: OPENAI_API_KEY environment variable is not set.", file=sys.stderr)
        sys.exit(1)
    openai.api_key = api_key

    print("Bedtime Story Generator (ages 5-10)")
    prompt_text = "What kind of story do you want to hear? "
    while True:
        try:
            user_input = input(prompt_text).strip()
        except EOFError:
            return
        if not user_input:
            print("No request provided. Goodnight!")
            return

        story, plan, requirements = generate_story_pipeline(user_input)
        if story is not None:
            break
        prompt_text = "Try a different idea: "

    print("\n--- Your Bedtime Story ---\n")
    print(story)

    handle_feedback_loop(story, plan, requirements)


if __name__ == "__main__":
    main()
