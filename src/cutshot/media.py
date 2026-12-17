"""Reading video files. All PyAV code lives in this module; the rest of cutshot never imports it.

Nothing here may assume a particular camera: every fact about a file is read from the file.
Time is always an exact `Fraction` of seconds, never a float.
"""

from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import av
from av.container import InputContainer
from av.error import FFmpegError
from av.rational import AVRational
from av.stream import Disposition


class MediaError(Exception):
    """A file could not be read as video (corrupt, not a video, or no usable video track)."""


# @dataclass writes __init__, __eq__ and __repr__ for us. frozen=True makes instances
# read-only after creation, much like a Java record.
@dataclass(frozen=True)
class AudioInfo:
    channels: int
    sample_rate: int
    start: Fraction
    """Seconds into the file where this audio starts. Not always the same as the video's."""


@dataclass(frozen=True)
class VideoInfo:
    width: int
    height: int
    bit_depth: int
    nominal_fps: Fraction | None
    """A hint only: variable frame rate files have no single rate, so use frame timestamps."""
    start: Fraction
    """Seconds into the file where the video starts (0 if the file does not say)."""
    duration: Fraction | None
    """Seconds, or None if the file does not say."""
    audio: AudioInfo | None
    """The default audio track, or None if the file has no sound."""


def probe(path: str | Path) -> VideoInfo:
    """Read the facts about a video file without decoding any frames.

    Uses the first video track that is not embedded cover art. If a file has several audio
    tracks, uses the one marked default, or else the first.

    Raises FileNotFoundError if the file is missing, and MediaError if it cannot be read
    or has no video track.
    """
    try:
        # "with" closes the file when the block ends, like Java's try-with-resources.
        with av.open(str(path)) as container:
            video = _main_video_stream(container, path)
            pixel_format = video.cctx.format
            if pixel_format is None:
                raise MediaError(f"Unknown pixel format in {path}")
            return VideoInfo(
                width=video.cctx.width,
                height=video.cctx.height,
                bit_depth=pixel_format.components[0].bits,
                nominal_fps=_rate(video.guessed_rate),
                start=_seconds(video.start_time, video.time_base) or Fraction(0),
                duration=_duration(container, video),
                audio=_audio_info(_main_audio_stream(container)),
            )
    except FileNotFoundError:
        raise  # a missing file is not a corrupt file: let the standard exception through
    except FFmpegError as error:
        # "from error" keeps the original as the cause, like Java's new X(msg, cause).
        raise MediaError(f"Cannot read {path}: {error}") from error


def _main_video_stream(container: InputContainer, path: str | Path) -> av.VideoStream:
    for stream in container.streams.video:
        # Some cameras and phones store a thumbnail as a one-frame "video track".
        if not stream.disposition & Disposition.attached_pic:
            return stream
    raise MediaError(f"No video track in {path}")


def _main_audio_stream(container: InputContainer) -> av.AudioStream | None:
    tracks = list(container.streams.audio)
    for stream in tracks:
        if stream.disposition & Disposition.default:
            return stream
    return tracks[0] if tracks else None


def _audio_info(stream: av.AudioStream | None) -> AudioInfo | None:
    if stream is None:
        return None
    return AudioInfo(
        channels=stream.cctx.channels,
        sample_rate=stream.cctx.sample_rate,
        start=_seconds(stream.start_time, stream.time_base) or Fraction(0),
    )


def _seconds(ticks: int | None, time_base: AVRational) -> Fraction | None:
    """Convert a stream's whole-number ticks to exact seconds."""
    if ticks is None:
        return None
    return ticks * Fraction(time_base.num, time_base.den)


def _duration(container: InputContainer, video: av.VideoStream) -> Fraction | None:
    from_stream = _seconds(video.duration, video.time_base)
    if from_stream is not None:
        return from_stream
    # Some formats only know the length of the whole file, in millionths of a second.
    if container.duration is not None:
        return Fraction(container.duration, av.time_base)
    return None


def _rate(value: AVRational) -> Fraction | None:
    """A frame rate as an exact fraction, or None if the file gives no usable rate."""
    if value.num <= 0 or value.den <= 0:
        return None
    return Fraction(value.num, value.den)
