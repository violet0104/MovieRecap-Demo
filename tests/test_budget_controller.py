import json
import logging
import subprocess

import pytest

import pipeline
from modules.budget_controller import enforce_duration_budget


class DummyClient:
    def __init__(self, responses):
        self.model_name = "dummy-model"
        self.responses = list(responses)
        self.calls = 0

    def generate(self, system, content):
        idx = min(self.calls, len(self.responses) - 1)
        self.calls += 1
        return self.responses[idx]


def make_events(duration):
    return [{"event_id": 0, "narration": "A long narration sentence here.", "audio_duration": duration}]


def test_strict_budget_raises_after_retries():
    events = make_events(50.0)
    client = DummyClient([json.dumps({"events": [{"event_id": 0, "narration": "Shorter narration."}]})])

    def synthesize(batch):
        for event in batch:
            event["audio_duration"] = 48.5

    with pytest.raises(RuntimeError, match="over the 45.4s budget after 2 compressions"):
        enforce_duration_budget(events, 45.4, client, synthesize, max_retries=2, strict=True)
    assert client.calls == 2


def test_soft_budget_warns_without_raising_after_retries(caplog):
    events = make_events(50.0)
    client = DummyClient([json.dumps({"events": [{"event_id": 0, "narration": "Shorter narration."}]})])

    def synthesize(batch):
        for event in batch:
            event["audio_duration"] = 48.5

    with caplog.at_level(logging.WARNING, logger="recap"):
        enforce_duration_budget(events, 45.4, client, synthesize, max_retries=2, strict=False)
    assert client.calls == 2
    assert any("strict_budget is disabled" in record.message for record in caplog.records)


def test_compression_stops_once_within_budget(caplog):
    events = make_events(50.0)
    client = DummyClient([json.dumps({"events": [{"event_id": 0, "narration": "Brief."}]})])

    def synthesize(batch):
        for event in batch:
            event["audio_duration"] = 40.0

    with caplog.at_level(logging.WARNING, logger="recap"):
        enforce_duration_budget(events, 45.4, client, synthesize, max_retries=2, strict=False)
    assert client.calls == 1
    assert not caplog.records


def test_default_config_sets_strict_budget_false():
    config = pipeline.load_config()
    assert config["recap"]["strict_budget"] is False


def test_pipeline_final_overrun_warns_when_not_strict(tmp_path, monkeypatch, caplog):
    movie = tmp_path / "movie.mp4"
    subprocess.run(
        ["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "testsrc=size=320x180:rate=24",
         "-t", "20", "-pix_fmt", "yuv420p", str(movie)],
        check=True,
    )
    srt = tmp_path / "movie.srt"
    srt.write_text("1\n00:00:01,000 --> 00:00:05,000\nHello world.\n")

    plan_json = json.dumps({
        "language": "en-US",
        "target_duration": 2.0,
        "events": [{
            "event_id": 0,
            "title": "Opening",
            "narration": "A slightly longer narration than the strict budget.",
            "event_span": {"start": 0.0, "end": 18.0},
            "candidate_clips": [{
                "start": 2.0, "end": 12.0, "anchor": 6.0,
                "description": "Opening shot.", "evidence_frame_ids": [0],
            }],
            "evidence_subtitle_ids": [1],
        }],
    })
    compress_json = json.dumps({"events": [{"event_id": 0, "narration": "Still slightly over budget."}]})
    client = DummyClient([plan_json, compress_json])

    def fake_synthesize(events, job_dir, voice, rate):
        audio_dir = job_dir / "audio"
        audio_dir.mkdir(exist_ok=True)
        for event in events:
            rel = f"audio/event_{event['event_id']:03d}.mp3"
            subprocess.run(
                ["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "sine=frequency=440",
                 "-t", "3.0", str(job_dir / rel)],
                check=True,
            )
            event["audio_path"] = rel
            event["audio_duration"] = 3.0

    monkeypatch.setattr(pipeline, "synthesize_events", fake_synthesize)
    config = pipeline.load_config()
    config["recap"]["target_ratio"] = 0.1  # 2.0s budget vs 3.0s audio
    config["recap"]["strict_budget"] = False
    config["model"]["max_retries"] = 1
    config["video"]["sampling_interval"] = 10
    config["output"]["directory"] = str(tmp_path / "outputs")
    config["output"]["burn_subtitles"] = False

    with caplog.at_level(logging.WARNING, logger="recap"):
        job_dir = pipeline.generate_recap(str(movie), str(srt), config, client=client)

    metadata = json.loads((job_dir / "metadata.json").read_text())
    assert (job_dir / "recap.mp4").exists()
    assert metadata["strict_budget"] is False
    assert metadata["within_budget"] is False
    assert metadata["budget_overrun_seconds"] == pytest.approx(1.0, abs=0.2)
    assert any("recap.mp4 is" in record.message for record in caplog.records)
