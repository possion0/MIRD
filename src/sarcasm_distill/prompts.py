# Instruction used when a sample carries no stored prompt.
RATIONALE_PROMPT = """Analyze the provided multimodal content (Image + Text) for sarcasm detection.
The image features are provided above.

Text: {text}

Based on the visual and textual features, provide your analysis:
1. Text sentiment analysis
2. Visual content interpretation
3. Text-image relationship
4. Sarcasm judgment

Analysis:"""

# Variant used when the model generates an analysis. The second item ends
# with two spaces; that is part of the template, do not "clean" it.
GENERATION_PROMPT = RATIONALE_PROMPT.replace(
    "2. Visual content interpretation\n",
    "2. Visual content interpretation  \n",
)

# Shorter instruction: default of the preference data and the one used at test time.
TEST_PROMPT = """Analyze this multimodal content for sarcasm detection.

Text: {text}

Based on the visual and textual features, provide your analysis:
1. Text sentiment analysis
2. Visual content interpretation
3. Text-image relationship
4. Sarcasm judgment

Analysis:"""

# Stand-in rationales for samples that come without one.
SARCASTIC_RATIONALE = (
    "The text expresses a sentiment that appears to contrast with typical visual expectations. "
    "Upon analyzing the multimodal features, there is an apparent contradiction between the textual tone "
    "and the visual content. The text uses language that seems positive or neutral on the surface, but the "
    "visual context suggests an opposing reality. This incongruity is a classic indicator of sarcasm. "
    "Conclusion: Yes, this is sarcastic."
)
PLAIN_RATIONALE = (
    "The text conveys a straightforward message that aligns well with the visual content. "
    "Both modalities express consistent sentiment and meaning. There is no apparent contradiction or "
    "ironic undertone detected between the text and image. The message appears genuine and direct. "
    "Conclusion: No, this is not sarcastic."
)

SARCASTIC_HINTS = ("yes, sarcasm", "is sarcastic", "sarcasm detected", "this is sarcastic", "sarcasm: yes")
PLAIN_HINTS = ("no sarcasm", "not sarcastic", "no, not sarcasm", "sarcasm: no", "this is not sarcastic")


def rationale_prompt(text):
    return RATIONALE_PROMPT.format(text=text)


def generation_prompt(text):
    return GENERATION_PROMPT.format(text=text)


def test_prompt(text):
    return TEST_PROMPT.format(text=text)


def fallback_rationale(label):
    return SARCASTIC_RATIONALE if label == 1 else PLAIN_RATIONALE


def label_from_rationale(text):
    """Best-effort label (1 = sarcastic) read off a free-form analysis."""
    lowered = text.lower()
    if any(hint in lowered for hint in SARCASTIC_HINTS):
        return 1, text
    if any(hint in lowered for hint in PLAIN_HINTS):
        return 0, text
    if "contradiction" in lowered or "ironic" in lowered:
        return 1, text
    return 0, text
