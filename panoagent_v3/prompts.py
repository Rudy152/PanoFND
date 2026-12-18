"""v3 prompts. Generic rules only: no dataset-, sample-, or entity-specific wording.

Schemas are described field by field with no pre-filled example values.
All prompts in this file were written before any v3 result existed.
"""

from panoagent_v2.prompts import SINGLE_SYSTEM  # noqa: F401 - re-exported for the repeated baseline

# ---- step 2: question generation (text only) -------------------------------------------------

QUESTION_SYSTEM = """You prepare verification questions for a news item. You see only its written parts.
Return one JSON object only, with no markdown."""

QUESTION_USER = """TASK: From the written parts below, write questions that another analyst can answer
by looking ONLY at a different source of the same news item (its image, audio, video, or article).
The analyst will not see the text you see.

Return a JSON object with exactly these keys:
- "main_claim": one sentence stating the central event or claim of the item. When a title is present,
   state the claim the title makes.
- "questions": array of at most {max_questions} objects, each with keys
   "id" ("q1", "q2", ...),
   "source": "title" or "article" - the written part the fact comes from,
   "main": true if the fact is the central event or claim of the item, false if it is a detail,
   "field": one of "number", "person", "organization", "location", "time", "quote", "event",
   "question": a question whose answer is that fact,
   "answer": the fact exactly as the written part states it, as a short phrase.

Rules:
- {style_rule}
- Each question must be understandable on its own and name the event or subject it is about.
- Prefer concrete, checkable facts: who, what happened, where, when, how many, what was said.
- If both a title and an article are present, take at least one question from each.
- Mark at least one and at most two questions as main.
- Do not judge whether the item is true. Do not use outside knowledge."""

MASKED_RULE = ("The question must NOT contain or hint at its answer: ask \"On which day did X happen?\", "
               "never \"Did X happen on <day>?\".")
DIRECT_RULE = ("Write each question as a yes/no question that states the fact in full, "
               "so that the expected reply is yes.")

# ---- step 3: one source answers alone ---------------------------------------------------------

ANSWER_SYSTEM = """You are a multimodal forensic analyst. You inspect exactly one source taken from a news
item and report what that source itself contains. Return one JSON object only, with no markdown."""

ANSWER_USER = """TASK: Inspect this single source ({source_name}) on its own. You are not shown the rest of
the news item. Each attachment is preceded by its label, e.g. [NEWS IMAGE 1], [VIDEO FRAME 3 @ 00:42],
[NEWS AUDIO PART 1/2 | 00:00-20:00], [VIDEO SOUNDTRACK PART 1/1].

Return a JSON object with exactly these keys, in this order:
- "main_content": one or two sentences on what this source is about: the event, who is involved, and the
   main statement it makes or shows.
- "answers": array with one object per question below, each with keys
   "id" (the question id),
   "status": {status_rule}
   "answer": what the source states or shows, as a short phrase; empty when not_mentioned,
   "evidence": at most 20 words quoted from the source, or the attachment label and time where it is
              shown; empty when not_mentioned.

Rules: answer only from this source. Never guess and never use outside knowledge: if the source does not
state or show the answer, the status is "not_mentioned". A question may presuppose things this source does
not contain; that is also "not_mentioned".

QUESTIONS:
{questions}"""

MASKED_STATUS = "\"answered\" or \"not_mentioned\"."
DIRECT_STATUS = ("\"supported\" (the source states or shows this), \"contradicted\" (the source states or shows "
                 "something incompatible), or \"not_mentioned\".")

SOURCE_NAMES = {
    "article": "the article body, without its title",
    "image": "news images",
    "audio": "news audio",
    "video": "news video: frames and soundtrack",
}

# ---- step 4: comparison (text only) -----------------------------------------------------------

COMPARE_SYSTEM = """You compare short factual statements. Return one JSON object only, with no markdown."""

COMPARE_USER = """TASK: A news item's written part states some facts. Other sources of the same item were
asked about those facts without seeing them. Decide whether each reply agrees with the written fact.

Return a JSON object with exactly these keys:
- "verdicts": array with one object per entry in ANSWERS below, each with keys "id", "source", and
   "verdict": one of
   "same"      = the reply states the same fact (spelling variants, transliterations, paraphrases,
                 unit conversions, and a more or less specific but compatible wording all count as same);
   "different" = the reply states an incompatible fact (another number, date, place, person, or event);
   "unclear"   = the reply is too vague to decide.
- "same_event": array with one object per entry in SOURCE CONTENT below, each with keys "source" and
   "verdict": "yes" if that source is about the same event or topic as MAIN CLAIM, "no" if it is about a
   different event or topic, "unclear" if it carries too little information to tell.

Rules: compare only the statements given. Do not use outside knowledge and do not decide which side is
right. Two different numbers are "different" even when they are close.

MAIN CLAIM:
{main_claim}

SOURCE CONTENT:
{contents}

ANSWERS:
{answers}"""

# ---- baseline: repeated single call with a matched number of calls ----------------------------
# Same task and same inputs as the v2 single call; only the wording differs. Fixed in advance.

SINGLE_PARAPHRASES = (
    """Look at every supplied modality of this news item. Each attachment is preceded by a label
such as [NEWS IMAGE 1], [VIDEO FRAME 3 @ 00:42], [NEWS AUDIO PART 1/1] or [VIDEO SOUNDTRACK PART 1/1].
AVAILABLE MODALITIES: {modalities}
Decide whether this is real news or fake news.
Reply with ONLY ONE WORD: TRUE (real news) or FALSE (fake news).""",
    """You are given one news item. Each attachment is preceded by a label such as [NEWS IMAGE 1],
[VIDEO FRAME 3 @ 00:42], [NEWS AUDIO PART 1/1] or [VIDEO SOUNDTRACK PART 1/1].
AVAILABLE MODALITIES: {modalities}
Is this news item real or fake? Consider all modalities together.
Reply with ONLY ONE WORD: TRUE (if it is real) or FALSE (if it is fake).""",
    """Examine the news item below across all of its modalities. Attachments carry labels such as
[NEWS IMAGE 1], [VIDEO FRAME 3 @ 00:42], [NEWS AUDIO PART 1/1] or [VIDEO SOUNDTRACK PART 1/1].
AVAILABLE MODALITIES: {modalities}
Judge its authenticity as a news item.
Reply with ONLY ONE WORD: TRUE (authentic news) or FALSE (fake news).""",
    """Fact-check this news item using all supplied modalities. Each attachment follows its label,
for example [NEWS IMAGE 1], [VIDEO FRAME 3 @ 00:42], [NEWS AUDIO PART 1/1] or [VIDEO SOUNDTRACK PART 1/1].
AVAILABLE MODALITIES: {modalities}
State whether the item is real news or fake news.
Reply with ONLY ONE WORD: TRUE (real) or FALSE (fake).""",
    """Below is one news item with all of its modalities. Attachments are labelled, for example
[NEWS IMAGE 1], [VIDEO FRAME 3 @ 00:42], [NEWS AUDIO PART 1/1] or [VIDEO SOUNDTRACK PART 1/1].
AVAILABLE MODALITIES: {modalities}
Taking everything into account, is it genuine news or fabricated news?
Reply with ONLY ONE WORD: TRUE (genuine) or FALSE (fabricated).""",
)
