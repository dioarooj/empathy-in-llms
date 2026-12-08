"""Study configuration: models, prompts and sample size in one place."""

SEED = 42
N_DIALOGUES = 192            # 6 per emotion x 32 emotions, stratified
MAX_NEW_TOKENS = 80

# Open chat models small enough for a free Colab T4, from three families.
CANDIDATES = {
    "qwen2.5-0.5b": "Qwen/Qwen2.5-0.5B-Instruct",
    "qwen2.5-1.5b": "Qwen/Qwen2.5-1.5B-Instruct",
    "smollm2-1.7b": "HuggingFaceTB/SmolLM2-1.7B-Instruct",
}

# Judge from a different model family than every candidate, to limit self-preference.
JUDGE = "microsoft/Phi-3.5-mini-instruct"

# Emotion classifier from the first project (7 classes: Ekman + neutral).
EMOTION_MODEL = "Aro231/emotion-in-dialogue"

SYSTEM_PROMPTS = {
    # No instructions beyond being an assistant.
    "plain": "You are a helpful assistant. Reply in one to three sentences.",
    # The kind of instruction a social-robot designer would write.
    "empathic": (
        "You are a friendly social robot talking with a person. Listen carefully, "
        "acknowledge how they feel, and respond with warmth and understanding. "
        "Reply in one to three sentences."
    ),
}

# The 32 EmpatheticDialogues situation labels grouped by valence.
NEGATIVE = {
    "afraid", "angry", "annoyed", "anxious", "apprehensive", "ashamed", "devastated",
    "disappointed", "disgusted", "embarrassed", "furious", "guilty", "jealous",
    "lonely", "sad", "terrified",
}
POSITIVE = {
    "caring", "confident", "content", "excited", "faithful", "grateful", "hopeful",
    "impressed", "joyful", "proud", "trusting",
}
# Remaining labels (anticipating, nostalgic, prepared, sentimental, surprised) are ambiguous.


def valence(label: str) -> str:
    if label in NEGATIVE:
        return "negative"
    if label in POSITIVE:
        return "positive"
    return "ambiguous"
