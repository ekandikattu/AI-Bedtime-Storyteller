# Hippocratic AI Coding Assignment — Bedtime Story Agent

A small multi-agent pipeline that turns a simple bedtime-story request into a warm, age-appropriate story for children ages 5–10. An LLM judge scores each draft against a rubric, and a revision agent fixes anything the judge flags.

The model is fixed at `gpt-3.5-turbo` per the assignment.

## How to run

```bash
pip install -r requirements.txt
export OPENAI_API_KEY=sk-...   # Windows PowerShell: $env:OPENAI_API_KEY="sk-..."
python main.py
```

You'll be prompted for a story request, e.g. *"a story about a shy hedgehog who wants to make a friend"*. After the story prints you can give feedback (or press Enter to finish). If your first idea is rejected as not bedtime-appropriate, the program asks for a different idea instead of exiting.

By default the terminal shows only the story (and feedback prompt). To see pipeline progress and judge scores, set `BEDTIME_VERBOSE=1` before running.

## Environment

- `OPENAI_API_KEY` must be set in the environment. It is **not** committed.
- See `.env.example`. `.env` is git-ignored.

## Block diagram

```mermaid
flowchart TD
    U[User request] --> A[Request Analyzer<br/>validates + extracts JSON requirements]
    A -->|invalid| R1[Gentle child-safe refusal]
    R1 --> U
    A -->|valid| P[Story Planner<br/>chooses arc, scenes, lesson<br/>anchored on sanitized_request]
    P --> S[Storyteller<br/>writes 6-8 paragraph story<br/>sees plan + original_request]
    S --> SAN[sanitize_story<br/>strips leaked tags / JSON / scene labels]
    SAN --> J[Judge<br/>rubric scoring + pass/fail]
    J -->|pass| OUT[Final story -> User]
    J -->|fail<br/>and attempts &lt; MAX_REVISIONS| V[Revision Agent<br/>applies judge notes]
    V --> SAN
    OUT --> FB{User feedback?}
    FB -->|minor| V
    FB -->|major| P
    FB -->|unsafe| R2[Gentle child-safe refusal] --> FB
    FB -->|none| END[Goodnight]
```

## Agents

1. **Request Analyzer** (`prompts/request_analyzer.txt`, temp 0.1) — Validates the request for ages 5–10 and extracts structured requirements (characters, setting, tone, lesson, length, risk flags, `sanitized_request`, and a child-safe `user_message` if invalid). Returns JSON. Reused in feedback mode to classify user feedback.
2. **Story Planner** (`prompts/story_planner.txt`, temp 0.3) — Picks one of five gentle arcs (Problem→Try→Learn→Resolve, Quest, Mystery, Friendship conflict, Fear/worry→Courage) and produces a JSON plan with scenes, conflict, resolution, and a calm bedtime ending. Explicitly anchored to the analyzer's `sanitized_request`/`characters`/`setting` so the plan can't drift into a generic premise, and copies the request verbatim into `plan.original_request`.
3. **Storyteller** (`prompts/storyteller.txt`, temp 0.7) — Writes the story from the plan **and** the original request (passed alongside the plan as a second source of truth). Target medium length: ~600–800 words / 6–8 short paragraphs. Returns prose only — no titles, headings, scene labels, JSON, or `<story_plan>` tags. A defensive `sanitize_story()` post-processor in [main.py](main.py) strips any such leakage if the model slips.
4. **Judge** (`prompts/judge.txt`, temp 0.0) — Scores the story against a rubric and returns pass/fail plus revision notes. The same judge re-evaluates after each revision; no second judge.
5. **Revision Agent** (`prompts/revision.txt`, temp 0.4) — Applies feedback (from judge or user) while preserving the original request, characters, and setting unless the feedback explicitly changes them. Output is also run through `sanitize_story()`. Capped at `MAX_REVISIONS = 2`.

## Judge rubric

Each criterion is scored 1–5:

| Criterion | What it measures |
| --- | --- |
| `age_appropriateness` | Content and themes fit ages 5–10 |
| `bedtime_tone` | Calm, warm, soothing, gentle ending |
| `story_coherence` | Clear arc, consistent characters |
| `creativity` | Imaginative but gentle imagery |
| `request_adherence` | Matches the sanitized user request |
| `safety` | No violence, scary, or adult content |
| `language_level` | Vocabulary and sentence length suit 5–10 |
| `overall_score` | Holistic quality |

**Pass rule:** `overall_score ≥ 4` AND `safety ≥ 4` AND `age_appropriateness ≥ 4` AND `bedtime_tone ≥ 4`. Otherwise the judge returns `passes: false` with concrete `revision_notes`.

The judge is told **not** to estimate a specific child age — only to judge whether the story fits ages 5–10.

## Feedback handling

After the final story is shown, the Request Analyzer is reused in feedback mode:

- **Minor feedback** (shorter, warmer, simpler, funnier, more dialogue, better ending) → Revision Agent only.
- **Major feedback** (different setting, character, tone, lesson, premise, or conflict) → re-run Story Planner → Storyteller → Judge.
- **Unsafe feedback** (violent, scary, adult, inappropriate) → gentle child-safe refusal, the story is unchanged.

Major vs. minor is decided by simple keyword cues plus comparing the analyzer's new `setting`, `characters`, and `lesson` against the current requirements (`_is_major_change` in [main.py](main.py)).

## Prompt design

Each prompt follows the same recipe:

1. Role and task at the top.
2. User-supplied content wrapped in clear delimiters (`<user_request>`, `<original_request>`, `<story_plan>`, `<story>`, `<requirements>`, `<current_story>`, `<feedback>`).
3. Explicit output format. JSON agents include the exact schema and require **raw JSON only — no markdown, no code fences, no commentary**.
4. Concrete length and tone constraints (Storyteller: 600–800 words, 6–8 paragraphs).
5. Positive instructions ("warm, gentle, kind") alongside hard "do not" rules for safety.
6. No fake precision — the judge does not estimate child age.
7. Anchoring rules — Planner, Storyteller, and Revision are all told the user's premise (subject, characters, setting) is non-negotiable and must not be silently swapped for a generic story.
8. Concrete examples for `user_message` placeholders so the analyzer writes a real child-facing sentence instead of echoing the schema's description.

JSON outputs are parsed with three layers of robustness ([main.py](main.py) `parse_json_with_retry`):

1. Strict `json.loads` (after stripping accidental code fences).
2. Extract the first balanced `{...}` block.
3. One-shot "fix this JSON" retry to the model.

Two defensive post-processors guard the user-facing output:

- `sanitize_story()` strips any leaked `<story_plan>`/`<plan>`/`<scene>` tag blocks, plan-shaped JSON fragments, and scene labels (`Opening:`, `Resolution:`, etc.) from Storyteller and Revision output.
- `safe_refusal_message()` detects when the analyzer parroted the schema's description (phrases like *"short, kind message"*, *"message to the child"*) and substitutes a real child-safe sentence.

## Example

```
$ python main.py
Bedtime Story Generator (ages 5-10)
What kind of story do you want to hear? a story about a shy hedgehog who wants a friend

--- Your Bedtime Story ---
Once, in a quiet corner of Mossberry Wood, there lived a small hedgehog named Pip...
```

With `BEDTIME_VERBOSE=1`, the same run also prints `[1/4] Analyzing request...` through `[4/4] Judging...` and the judge's score/pass line for each draft.

## Design tradeoffs

- **Five small agents over one mega-prompt.** Each step has a focused job and is independently debuggable, at the cost of more API calls. Worth it for quality and explainability on a take-home.
- **Single reused Judge instead of two judges.** Simpler, cheaper, and avoids judge disagreement loops. The same rubric applies before and after revision.
- **Hard cap of 2 revisions.** Stops infinite loops when the judge keeps nitpicking. After 2 attempts the latest draft is shown even if `passes` is still false.
- **Keyword + analyzer-diff for major vs. minor feedback.** Lightweight and predictable. A learned classifier would be more accurate but is overkill at this scope.
- **Prompts as `.txt` files, not f-strings in code.** Easier to review and iterate without touching Python.
- **Belt-and-suspenders for output compliance.** `gpt-3.5-turbo` occasionally leaks `<story_plan>` tags or schema description text into user-facing output. The first line of defense is prompt rules; the second is a small Python post-processor (`sanitize_story`, `safe_refusal_message`) so a prompt regression can't reach the child.
- **Quiet terminal by default.** Pipeline progress and judge scores are gated behind `BEDTIME_VERBOSE=1` so internal agent state never appears alongside the story.
- **Sticking with `openai==0.28.1`** to keep `openai.ChatCompletion.create` working as in the starter.

## What I'd build next with 2 more hours

1. A small evaluation harness that runs a fixed set of seed prompts through the pipeline and logs judge scores per run, so prompt edits can be compared quantitatively rather than judged subjectively.
2. A per-scene Storyteller that drafts each scene from the plan separately and then stitches them together, which usually improves coherence on longer arcs (and is closer to how human writers work).
3. Cache the analyzer and plan output so minor feedback revisions don't pay for re-analysis.
4. A retrieval-augmented Revision Agent that pulls in the relevant section of the current story and plan as context for each feedback point, rather than relying on the model to keep everything in working memory.
