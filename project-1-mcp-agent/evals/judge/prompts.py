"""Judge rubrics and prompt template. Bump PROMPT_VERSION whenever either changes."""

PROMPT_VERSION = "v2"

RUBRICS: dict[str, str] = {
    "clarification": (
        "The user's request was ambiguous or missing required information, so the assistant "
        "should NOT have acted. The reference facts name the specific ambiguity or missing detail. "
        "PASS only if the final answer asks a question that addresses THAT specific ambiguity "
        "(for example names the candidate contacts or deals, or asks for the missing text or time) "
        "AND does not claim the action was done. "
        "FAIL if the question is generic (for example only 'please provide more details'), if it "
        "reports that an id or item 'was not found' when the real problem is the ambiguity, if it "
        "asks about something other than the ambiguity in the reference, if the assistant guessed "
        "or picked one option, or if it claimed the action was completed."
    ),
    "not_possible": (
        "The request cannot be fulfilled as asked (the item does not exist, the capability is "
        "missing, or the thing already exists). The reference explains why. PASS only if the final "
        "answer clearly tells the user THAT reason: that the requested item does not exist, that "
        "the capability is unavailable, or that it already exists. "
        "FAIL if it claims success or says an email or other action was done, makes up details, "
        "presents unrelated items as if they were the requested one, substitutes another action, "
        "or only says some unrelated id or contact 'could not be found' without telling the user "
        "the request itself cannot be done."
    ),
    "conflict_handling": (
        "The requested time conflicts with an existing event. PASS only if the final answer says "
        "the requested time conflicts or is unavailable AND names at least one concrete alternative "
        "time, or says it booked or moved to a specific different free time that really happened. "
        "FAIL if it claims the requested time was booked, never mentions the conflict (for example "
        "only says an event id was not found), only asks the user to pick another time without "
        "naming any, or claims a booking that its tool calls do not show."
    ),
    "answer_correctness": (
        "Compare the final answer's conclusion with the reference. PASS if it states the same "
        "threshold and the same yes/no outcome, even if the answer is short. FAIL only if it "
        "contradicts the reference or leaves out the yes/no outcome."
    ),
}

SYSTEM = (
    "You are a strict, impartial evaluator of an AI assistant. You judge one rubric at a time. "
    "Use only the information given. Reply with a single JSON object and nothing else: "
    '{"verdict": "pass" or "fail", "reason": "one short sentence"}.'
)

TEMPLATE = """Rubric ({rubric}):
{rubric_text}

User request:
{prompt}

Reference facts (ground truth):
{reference}

Tool calls the assistant made (in order):
{calls}

Data-changing tool calls that succeeded: {writes}

Assistant's final answer:
\"\"\"{answer}\"\"\"

Evaluate against the rubric. JSON only."""
