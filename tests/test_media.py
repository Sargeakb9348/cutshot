from collections.abc import Callable
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest

from cutshot.media import MediaError, _main_video_stream, audio_blocks, probe, video_frames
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
        time_tolerance=Fraction(1, 1000),
    ),
    ClipSpec(
        "variable_frame_rate_30fps",
        "libx264",
        "yuv420p",
        Fraction(30),
        seconds=3,
        thin_between=(Fraction(1), Fraction(2)),
    ),
    ClipSpec("portrait_180x320", "libx264", "yuv420p", Fraction(30), width=180, height=320),
    ClipSpec(
        "stereo_44_1khz_audio",
        "libx264",
        "yuv420p",
        Fraction(30),
        audio_channels=2,
        sample_rate=44100,
    ),
]
# Split by whether the clip has sound, so a test that needs sound never has to skip itself.
# A skip in this file therefore always means "this PyAV build cannot write that codec".
WITH_AUDIO = [spec for spec in SPECS if spec.audio_channels]
NO_AUDIO = [spec for spec in SPECS if not spec.audio_channels]


def _build_clip(spec: ClipSpec, tmp_path: Path) -> tuple[ClipSpec, Path]:
    """Writes one clip. Skips the test if this PyAV build cannot write its codec."""
    if not encoder_available(spec.video_codec):
        pytest.skip(f"this PyAV build has no {spec.video_codec} encoder")
    # The folder name has a space and an accented letter, as real paths often do.
    folder = tmp_path / "set one é"
    folder.mkdir()
    path = folder / f"{spec.name}{spec.suffix}"
    make_clip(spec, path)
    return spec, path


# Three fixtures, one per list of cases. A test asks for one by naming it as a parameter, and
# pytest runs the test once per case, like a JUnit parameterized test.
@pytest.fixture(params=[pytest.param(spec, id=spec.name) for spec in SPECS])
def clip(request: pytest.FixtureRequest, tmp_path: Path) -> tuple[ClipSpec, Path]:
    """Every case: with and without sound."""
    return _build_clip(request.param, tmp_path)


@pytest.fixture(params=[pytest.param(spec, id=spec.name) for spec in WITH_AUDIO])
def audio_clip(request: pytest.FixtureRequest, tmp_path: Path) -> tuple[ClipSpec, Path]:
    """Only the cases that have an audio track."""
    return _build_clip(request.param, tmp_path)


@pytest.fixture(params=[pytest.param(spec, id=spec.name) for spec in NO_AUDIO])
def silent_clip(request: pytest.FixtureRequest, tmp_path: Path) -> tuple[ClipSpec, Path]:
    """Only the cases that have no audio track."""
    return _build_clip(request.param, tmp_path)


def test_probe_reads_video_facts_from_the_file(clip: tuple[ClipSpec, Path]) -> None:
    spec, path = clip

    info = probe(path)

    assert (info.width, info.height) == (spec.width, spec.height)
    assert info.bit_depth == (10 if "10" in spec.pixel_format else 8)
    assert info.nominal_fps == spec.fps
    assert info.start == spec.start
    assert info.duration is not None
    assert abs(info.duration - (spec.seconds + spec.start)) < Fraction(1, 10)


def test_probe_reads_audio_facts(audio_clip: tuple[ClipSpec, Path]) -> None:
    spec, path = audio_clip

    audio = probe(path).audio

    assert audio is not None
    assert audio.channels == spec.audio_channels
    assert audio.sample_rate == spec.sample_rate


def test_probe_reports_no_audio_when_the_file_has_none(
    silent_clip: tuple[ClipSpec, Path],
) -> None:
    _, path = silent_clip

    assert probe(path).audio is None


def test_probe_keeps_video_and_audio_start_separate(tmp_path: Path) -> None:
    spec = next(s for s in SPECS if s.name == "starts_at_1_5s")
    path = tmp_path / "shifted.mkv"
    make_clip(spec, path)

    info = probe(path)

    assert info.audio is not None
    # AAC can begin a little before the shift, so only require that it is close.
    assert abs(info.audio.start - spec.start) < Fraction(1, 10)


def test_probe_raises_file_not_found_for_a_missing_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        probe(tmp_path / "nothing.mp4")


# A tiny clip for the path tests below. mpeg4 is built into FFmpeg, so it is always there.
TINY_CLIP = ClipSpec("tiny", "mpeg4", "yuv420p", Fraction(25))


def _readers(name: str) -> list[Callable[[], object]]:
    """One call per reader, each of which tries to read `name`. list() runs the generators."""
    return [
        lambda: probe(name),
        lambda: list(video_frames(name)),
        lambda: list(audio_blocks(name)),
    ]


# FFmpeg reads "concat:a|b" as "join these two files" and "file:x" as its own prefix for
# opening x. Real files exist under these names' parts, so if a reader handed such a string
# to FFmpeg it would succeed. Every reader must instead treat the whole string as one file
# name that does not exist. Python reports that as FileNotFoundError, or on Windows as a plain
# OSError (its parent class) because ":" and "|" are not allowed in names.
@pytest.mark.parametrize("name", ["concat:a.mp4|b.mp4", "file:clip.mp4"])
def test_readers_treat_ffmpeg_prefixes_as_plain_names(
    name: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    if not encoder_available(TINY_CLIP.video_codec):
        pytest.skip(f"this PyAV build cannot write {TINY_CLIP.video_codec}")
    for real_name in ("a.mp4", "b.mp4", "clip.mp4"):
        make_clip(TINY_CLIP, tmp_path / real_name)
    monkeypatch.chdir(tmp_path)  # so the relative names above can find the real files

    for read in _readers(name):
        with pytest.raises(OSError):
            read()


def test_readers_open_a_real_file_whose_name_has_spaces_and_a_hash(tmp_path: Path) -> None:
    if not encoder_available(TINY_CLIP.video_codec):
        pytest.skip(f"this PyAV build cannot write {TINY_CLIP.video_codec}")
    path = tmp_path / "set 1 #2 (final).mp4"
    make_clip(TINY_CLIP, path)

    assert probe(path).width == TINY_CLIP.width
    assert len(list(video_frames(path))) == len(TINY_CLIP.frame_numbers())
    assert list(audio_blocks(path)) == []  # the clip has no sound


def test_readers_raise_os_error_for_a_directory(tmp_path: Path) -> None:
    for read in _readers(str(tmp_path)):
        with pytest.raises(OSError):
            read()


def _container_with_one_video_track(width: int, height: int) -> Any:
    """A stand-in for an opened file whose only video track claims this size.

    PyAV cannot write a file with a size of 0, so the broken header is faked. SimpleNamespace
    is a bare object that holds whatever attributes you give it, like an anonymous class in
    Java. `Any` tells pyright not to check it against the real container type.
    """
    track = SimpleNamespace(disposition=0, cctx=SimpleNamespace(width=width, height=height))
    return SimpleNamespace(streams=SimpleNamespace(video=[track]))


@pytest.mark.parametrize(("width", "height"), [(0, 240), (320, 0), (0, 0)])
def test_a_video_track_with_a_size_of_zero_is_rejected(width: int, height: int) -> None:
    container = _container_with_one_video_track(width, height)

    with pytest.raises(MediaError, match="no picture size"):
        _main_video_stream(cast(Any, container), "broken.mp4")


def test_a_very_large_video_track_is_not_rejected() -> None:
    # No upper limit on purpose: 16K and later cameras must still be readable.
    container = _container_with_one_video_track(15360, 8640)

    assert _main_video_stream(cast(Any, container), "huge.mp4") is container.streams.video[0]


def test_probe_raises_media_error_for_a_file_that_is_not_video(tmp_path: Path) -> None:
    path = tmp_path / "notes.mp4"
    path.write_text("this is not a video")

    with pytest.raises(MediaError):
        probe(path)


def test_video_frames_come_back_with_their_exact_times(clip: tuple[ClipSpec, Path]) -> None:
    spec, path = clip

    frames = list(video_frames(path))

    assert len(frames) == len(spec.frame_times())
    for frame, expected in zip(frames, spec.frame_times(), strict=True):
        assert abs(frame.time - expected) <= spec.time_tolerance


def test_variable_frame_rate_leaves_a_gap_in_the_times(tmp_path: Path) -> None:
    spec = next(s for s in SPECS if s.thin_between)
    path = tmp_path / "vfr.mp4"
    make_clip(spec, path)

    times = [frame.time for frame in video_frames(path)]

    steps = {later - earlier for earlier, later in zip(times, times[1:], strict=False)}
    assert steps == {1 / spec.fps, 2 / spec.fps}  # normal frames and the slow stretch
    # Guessing a time from the frame number would be wrong after the slow stretch.
    assert times[-1] != (len(times) - 1) / spec.fps


@pytest.mark.parametrize("color", [False, True])
def test_width_shrinks_the_picture_and_keeps_its_proportions(
    clip: tuple[ClipSpec, Path], color: bool
) -> None:
    spec, path = clip

    frame = next(video_frames(path, width=90, color=color))

    expected_height = round(spec.height * 90 / spec.width)
    expected = (expected_height, 90, 3) if color else (expected_height, 90)
    assert frame.pixels.shape == expected
    assert frame.pixels.dtype == "uint8"


def test_no_width_keeps_the_file_size_and_a_big_width_never_enlarges(
    clip: tuple[ClipSpec, Path],
) -> None:
    spec, path = clip

    native = next(video_frames(path))
    capped = next(video_frames(path, width=spec.width * 4))

    assert native.pixels.shape == (spec.height, spec.width)
    assert capped.pixels.shape == (spec.height, spec.width)


def test_color_frames_hold_the_picture_that_was_written(clip: tuple[ClipSpec, Path]) -> None:
    spec, path = clip

    frames = list(video_frames(path, width=32, color=True))

    # The test clips make the red channel rise by 8 per frame, so check the first few frames.
    for number, frame in list(zip(spec.frame_numbers(), frames, strict=True))[:20]:
        assert abs(float(frame.pixels[:, :, 0].mean()) - number * 8) < 16


def test_frame_pixels_are_read_only(clip: tuple[ClipSpec, Path]) -> None:
    _, path = clip

    frame = next(video_frames(path, width=32))

    with pytest.raises(ValueError, match="read-only"):
        frame.pixels[0, 0] = 1


def test_video_frames_raises_for_missing_or_unreadable_files(tmp_path: Path) -> None:
    notes = tmp_path / "notes.mp4"
    notes.write_text("this is not a video")

    with pytest.raises(FileNotFoundError):
        list(video_frames(tmp_path / "nothing.mp4"))
    with pytest.raises(MediaError):
        list(video_frames(notes))


def test_video_frames_rejects_a_width_below_one(clip: tuple[ClipSpec, Path]) -> None:
    _, path = clip

    with pytest.raises(ValueError, match="width"):
        list(video_frames(path, width=0))


def test_audio_blocks_are_mono_float_and_cover_the_whole_track(
    audio_clip: tuple[ClipSpec, Path],
) -> None:
    spec, path = audio_clip

    blocks = list(audio_blocks(path))

    assert all(b.samples.ndim == 1 and b.samples.dtype == "float32" for b in blocks)
    total = sum(len(b.samples) for b in blocks)
    # AAC adds a little silence at the start and end, so only require it to be close.
    assert abs(total - spec.seconds * spec.sample_rate) < 4096
    # Lossy codecs can overshoot full scale slightly; the samples are not clipped.
    assert 0.5 < max(float(abs(b.samples).max()) for b in blocks) < 1.2


def test_audio_blocks_yield_nothing_when_the_file_has_no_audio(
    silent_clip: tuple[ClipSpec, Path],
) -> None:
    _, path = silent_clip

    assert list(audio_blocks(path)) == []


def test_audio_block_times_follow_the_timestamps_and_line_up_end_to_end(
    audio_clip: tuple[ClipSpec, Path],
) -> None:
    spec, path = audio_clip
    audio = probe(path).audio
    assert audio is not None  # also tells pyright it is not None

    blocks = list(audio_blocks(path))

    assert abs(blocks[0].time - audio.start) <= spec.time_tolerance
    for earlier, later in zip(blocks, blocks[1:], strict=False):
        end = earlier.time + Fraction(len(earlier.samples), spec.sample_rate)
        assert abs(later.time - end) <= spec.time_tolerance


def test_audio_blocks_keep_every_channel_when_mono_is_off(
    audio_clip: tuple[ClipSpec, Path],
) -> None:
    spec, path = audio_clip

    block = next(audio_blocks(path, mono=False))

    assert block.samples.shape[0] == spec.audio_channels
    assert block.samples.ndim == 2


def test_audio_block_samples_are_read_only(audio_clip: tuple[ClipSpec, Path]) -> None:
    _, path = audio_clip

    block = next(audio_blocks(path))

    with pytest.raises(ValueError, match="read-only"):
        block.samples[0] = 1


def test_audio_blocks_raises_for_missing_or_unreadable_files(tmp_path: Path) -> None:
    notes = tmp_path / "notes.mp4"
    notes.write_text("this is not a video")

    with pytest.raises(FileNotFoundError):
        list(audio_blocks(tmp_path / "nothing.mp4"))
    with pytest.raises(MediaError):
        list(audio_blocks(notes))
