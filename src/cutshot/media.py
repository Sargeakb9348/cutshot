"""Reading video files. All PyAV code lives in this module; the rest of cutshot never imports it.

Nothing here may assume a particular camera: every fact about a file is read from the file.
Time is always an exact `Fraction` of seconds, never a float.
"""

import itertools
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import av
import numpy as np
from av.container import InputContainer
from av.error import FFmpegError
from av.rational import AVRational
from av.stream import Disposition
from av.video.reformatter import Interpolation
from numpy.typing import NDArray


class MediaError(Exception):
    """A file could not be read as video (corrupt, not a video, or no usable video track)."""


# @contextmanager turns a generator into something "with" can use. Code before the "yield"
# runs on entering the block, code after it on leaving, like Java's try-with-resources.
@contextmanager
def _open(path: str | Path) -> Iterator[InputContainer]:
    """Open a video file for reading, and close it when the "with" block ends.

    Python opens the file and gives FFmpeg the open file, not the path. If FFmpeg got a
    string it would treat "http://...", "concat:..." or "pipe:..." as instructions, not as
    a file name, which would break the rule that cutshot runs locally. A path that is not
    a real file raises OSError, whatever it looks like.

    Raises FileNotFoundError if the file is missing, or another OSError (its parent class)
    if the operating system will not open it: Windows rejects names such as "http://...",
    and a directory gives PermissionError on Windows and IsADirectoryError on Linux.
    Raises MediaError if FFmpeg cannot read the file.

    Because the "with open" sits around the "yield", the file also closes when a generator
    that uses this helper is closed or discarded before it finishes.
    """
    with open(path, "rb") as file:
        try:
            with av.open(file, mode="r") as container:  # "r" = reading, so an InputContainer
                yield container
        except FileNotFoundError:
            # PyAV's own FileNotFoundError is also an FFmpegError. Let it through unchanged,
            # as before, instead of turning it into a MediaError below.
            raise
        except FFmpegError as error:
            # "from error" keeps the original as the cause, like Java's new X(msg, cause).
            raise MediaError(f"Cannot read {path}: {error}") from error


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


# eq=False because numpy arrays cannot be compared with == to get one yes/no answer (it
# compares every pixel), so the generated equals() would fail. Frames compare by identity.
@dataclass(frozen=True, eq=False)
class VideoFrame:
    time: Fraction
    """When the frame is shown, in exact seconds from the start of the file."""
    pixels: NDArray[np.uint8]
    """Height x width for grayscale, or height x width x 3 (red, green, blue) for color.
    Always 8-bit, even when the file is 10-bit. Read-only."""


# eq=False for the same reason as VideoFrame: the samples are a numpy array.
@dataclass(frozen=True, eq=False)
class AudioBlock:
    time: Fraction
    """When the first sample is played, in exact seconds from the start of the file."""
    samples: NDArray[np.float32]
    """Loudness values, normally within -1 to 1 (lossy codecs can overshoot a little; we do not
    clip). One-dimensional (one value per sample) when mixed down
    to mono, otherwise channels x samples. Read-only."""


def probe(path: str | Path) -> VideoInfo:
    """Read the facts about a video file without decoding any frames.

    Uses the first video track that is not embedded cover art. If a file has several audio
    tracks, uses the one marked default, or else the first.

    Raises FileNotFoundError if the file is missing (or another OSError if it cannot be
    opened, such as a directory), and MediaError if it cannot be read, has no video track,
    or the video track claims a picture size of 0.
    """
    with _open(path) as container:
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


def _main_video_stream(container: InputContainer, path: str | Path) -> av.VideoStream:
    for stream in container.streams.video:
        # Some cameras and phones store a thumbnail as a one-frame "video track".
        if not stream.disposition & Disposition.attached_pic:
            # A damaged header can report a size of 0, which no picture can have. There is
            # deliberately no upper limit, so future high-resolution cameras still work.
            if stream.cctx.width < 1 or stream.cctx.height < 1:
                raise MediaError(f"Video track in {path} has no picture size")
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


def video_frames(
    path: str | Path, *, width: int | None = None, color: bool = False
) -> Iterator[VideoFrame]:
    """Yield every frame of the main video track, in display order, with its exact time.

    `width` shrinks the picture to that many pixels wide, keeping its proportions; it never
    enlarges, and None keeps the file's own size. `color=False` gives grayscale, which is
    what motion analysis needs. Color uses PyAV's default conversion, not yet checked
    against HD footage.

    This is a generator: nothing is opened or checked until you start looping, so a missing
    file raises FileNotFoundError at the first step, not at the call. The file is closed when
    the loop finishes or the generator is discarded.

    Raises ValueError for a width below 1, OSError (FileNotFoundError for a missing file) if
    the file cannot be opened, and MediaError for an unreadable file, a file with no video
    track (or one whose size is 0), or a frame that has no timestamp.

    With `width=None` every frame comes back at the file's own size, which is large for 4K
    footage: pass `width` for analysis so each frame stays small.
    """
    if width is not None and width < 1:
        raise ValueError(f"width must be at least 1, got {width}")
    with _open(path) as container:
        video = _main_video_stream(container, path)
        video.cctx.thread_type = "AUTO"  # decode on several CPU cores
        size = _scaled_size(video.cctx.width, video.cctx.height, width)
        pixel_format = "rgb24" if color else "gray"
        # "yield" hands out one frame and pauses here until the caller asks for the next,
        # like a Java Iterator, so a whole video is never held in memory.
        for frame in container.decode(video):
            time = _seconds(frame.pts, frame.time_base)
            if time is None:
                raise MediaError(f"A frame in {path} has no timestamp")
            picture = frame.reformat(
                width=size[0],
                height=size[1],
                format=pixel_format,
                interpolation=Interpolation.AREA,  # averages pixels: less noise than skipping
            )
            pixels = picture.to_ndarray().astype(np.uint8, copy=False)  # gray/rgb24 are 8-bit
            pixels.flags.writeable = False
            yield VideoFrame(time=time, pixels=pixels)


def audio_blocks(path: str | Path, *, mono: bool = True) -> Iterator[AudioBlock]:
    """Yield the sound of the default audio track, one block per decoded chunk, in order.

    A block is whatever size the file's codec produces (often 1024 samples), so sizes differ
    between cameras. Cutting blocks into equal windows is left to the analysis code. Each
    block's time comes from its own timestamp, never from counting samples. The sample rate
    is the file's own (see `probe`); nothing is resampled.

    `mono=True` averages all channels into one. `mono=False` keeps every channel.

    A file with no audio track yields nothing. Like `video_frames`, this is a generator, so
    a missing file raises FileNotFoundError only when you start looping.

    Raises OSError (FileNotFoundError for a missing file) if the file cannot be opened, and
    MediaError for an unreadable file or a block that has no timestamp.
    """
    with _open(path) as container:
        audio = _main_audio_stream(container)
        if audio is None:
            return
        # Files store sound in different layouts (16-bit integers, floats, interleaved
        # or one row per channel). The resampler converts them all to one layout, and
        # because rate and channel layout are left alone, it changes nothing else.
        resampler = av.AudioResampler(format="fltp")
        # Iterate through each 'chunk' of audio from the codec (all channels).
        # The final None asks the resampler to hand back anything it is still holding.
        for decoded in itertools.chain(container.decode(audio), [None]):
            # PyAV calls these 'AudioFrames'. Referenced as 'blocks' or 'AudioBlocks'
            # in the code.
            for frame in resampler.resample(decoded):
                time = _seconds(frame.pts, frame.time_base)
                if time is None:
                    raise MediaError(f"A block of audio in {path} has no timestamp")
                # channels x samples. The resampler made them float32; astype only tells
                # the type checker so (copy=False means no real copy).
                samples = frame.to_ndarray().astype(np.float32, copy=False)
                if mono:
                    samples = samples.mean(axis=0, dtype=np.float32)
                samples.flags.writeable = False
                yield AudioBlock(time=time, samples=samples)


def _scaled_size(source_width: int, source_height: int, width: int | None) -> tuple[int, int]:
    """The (width, height) to shrink to, keeping proportions and never enlarging."""
    if width is None or width >= source_width:
        return source_width, source_height
    return width, max(1, round(source_height * width / source_width))
