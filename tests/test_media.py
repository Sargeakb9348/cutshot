from fractions import Fraction
from pathlib import Path

import pytest

from cutshot.media import MediaError, probe
from tests.clips import ClipSpec, encoder_available, make_clip

# Each case is a camera that is not Kyle's, plus Kyle's own. Every test below runs once per case.
SPECS = [
    ClipSpec("h264_8bit_mono_30fps", "libx264", "yuv420p", Fraction(30), audio_channels=1),
    ClipSpec(
        "hevc_10bit_stereo_59_94fps",
        "libx265",
        "yuv420p10le",
        Fraction(60000, 1001),
        audio_channels=2,
    ),
    ClipSpec("mpeg4_no_audio_25fps", "mpeg4", "yuv420p", Fraction(25)),
    ClipSpec(
        "starts_at_1_5s",
        "libx264",
        "yuv420p",
        Fraction(30),
        audio_channels=2,
        start=Fraction(3, 2),
        suffix=".mkv",
    ),
]


@pytest.fixture(params=[pytest.param(spec, id=spec.name) for spec in SPECS])
def clip(request: pytest.FixtureRequest, tmp_path: Path) -> tuple[ClipSpec, Path]:
    """Builds one clip per case. A case is skipped if this PyAV build cannot write its codec."""
    spec: ClipSpec = request.param
    if not encoder_available(spec.video_codec):
        pytest.skip(f"this PyAV build has no {spec.video_codec} encoder")
    # The folder name has a space and an accented letter, as real paths often do.
    folder = tmp_path / "set one é"
    folder.mkdir()
    path = folder / f"{spec.name}{spec.suffix}"
    make_clip(spec, path)
    return spec, path


def test_probe_reads_video_facts_from_the_file(clip: tuple[ClipSpec, Path]) -> None:
    spec, path = clip

    info = probe(path)

    assert (info.width, info.height) == (spec.width, spec.height)
    assert info.bit_depth == (10 if "10" in spec.pixel_format else 8)
    assert info.nominal_fps == spec.fps
    assert info.start == spec.start
    assert info.duration is not None
    assert abs(info.duration - (spec.seconds + spec.start)) < Fraction(1, 10)


def test_probe_reads_audio_facts_or_reports_none(clip: tuple[ClipSpec, Path]) -> None:
    spec, path = clip

    audio = probe(path).audio

    if spec.audio_channels == 0:
        assert audio is None
    else:
        assert audio is not None
        assert audio.channels == spec.audio_channels
        assert audio.sample_rate == 48000


def test_probe_keeps_video_and_audio_start_separate(tmp_path: Path) -> None:
    spec = SPECS[-1]
    path = tmp_path / "shifted.mkv"
    make_clip(spec, path)

    info = probe(path)

    assert info.audio is not None
    # AAC can begin a little before the shift, so only require that it is close.
    assert abs(info.audio.start - spec.start) < Fraction(1, 10)


def test_probe_raises_file_not_found_for_a_missing_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        probe(tmp_path / "nothing.mp4")


def test_probe_raises_media_error_for_a_file_that_is_not_video(tmp_path: Path) -> None:
    path = tmp_path / "notes.mp4"
    path.write_text("this is not a video")

    with pytest.raises(MediaError):
        probe(path)
