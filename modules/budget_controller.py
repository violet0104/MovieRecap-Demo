import json
import logging
from pathlib import Path

PROMPT = (Path(__file__).parent.parent / "prompts" / "narration_compression.txt").read_text()
MARGIN = 0.5  # seconds kept free for encoding / timebase rounding
log = logging.getLogger("recap")


def estimate_word_budget(target_duration, words_per_minute=150, factor=0.95):
    return int(factor * target_duration / 60 * words_per_minute)


def enforce_duration_budget(events, budget, client, synthesize, max_retries=2, strict=True):
    """Compress narration until the measured TTS total fits the budget.
    `synthesize(events)` re-runs TTS for the given events in place.
    When `strict` is False, exceeding the budget after retries logs a warning instead of raising."""
    for attempt in range(max_retries + 1):
        total = sum(e["audio_duration"] for e in events)
        if total <= budget - MARGIN:
            return
        if attempt == max_retries:
            break
        words = sum(len(e["narration"].split()) for e in events)
        request = {
            "target_duration": budget - MARGIN,
            "current_duration": total,
            "target_total_words": max(1, int(words * max(budget - MARGIN, 0.5) / total * 0.95)),
            "events": [
                {"event_id": e["event_id"], "narration": e["narration"], "audio_duration": e["audio_duration"]}
                for e in events
            ],
        }
        revised = {e["event_id"]: e["narration"] for e in json.loads(client.generate(PROMPT, json.dumps(request)))["events"]}
        changed = [e for e in events if revised.get(e["event_id"], e["narration"]) != e["narration"]]
        for event in changed:
            event["narration"] = revised[event["event_id"]]
        synthesize(changed)
    message = f"Narration audio is {total:.1f}s, over the {budget:.1f}s budget after {max_retries} compressions"
    if strict:
        raise RuntimeError(message)
    log.warning("%s; continuing because strict_budget is disabled", message)
