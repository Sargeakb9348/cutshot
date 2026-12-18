"""Builds small test video files with PyAV, so tests need no system ffmpeg and no real footage."""

from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import av
import numpy as np
from av.container import OutputContainer
from av.error import FFmpegError

DEFAULT_SAMPLE_RATE = 48000
AAC_BLOCK = 1024  # samples per audio block that the AAC encoder takes


@dataclass(frozen=True)
class ClipSpec:
    """What a test clip should look like. Defaults are a short, tiny, silent clip."""

    name: str
    video_codec: str
    pixel_format: str
    fps: Fraction
    audio_channels: int = 0  # 0 means no audio track at all
    sample_rate: int = DEFAULT_SAMPLE_RATE  # audio samples per second; cameras differ
    start: Fraction = Fraction(0)  # seconds the first frame and sound are shifted by
    suffix: str = ".mp4"
    seconds: int = 1
    # How far a stored time may differ from the ideal one. Zero for most formats; Matroska
    # stores whole milliseconds, so it cannot hold a time like 1/30 s exactly.
    time_tolerance: Fraction = Fraction(0)
    width: int = 320
    height: int = 240
    # A (from, to) window in seconds in which every other frame is left out, which makes the
    # clip variable frame rate: frame times stop being evenly spaced.
    thin_between: tuple[Fraction, Fraction] | None = None

    def frame_numbers(self) -> list[int]:
        """Which frames of the full-rate sequence were actually written, counted from 0."""
        total = round(self.seconds * self.fps)
        if self.thin_between is None:
            return list(range(total))
        first, last = (round(t * self.fps) for t in self.thin_between)
        return [n for n in range(total) if not (first <= n < last and n % 2)]

    def frame_times(self) -> list[Fraction]:
        """The exact time of each written frame, in seconds from the start of the file."""
        return [self.start + n / self.fps for n in self.frame_numbers()]


def encoder_available(codec: str) -> bool:
    """Whether this PyAV build can write the codec (builds differ, for licensing reasons)."""
    try:
        av.Codec(codec, "w")
    except FFmpegError:
        return False
    return True


def make_clip(spec: ClipSpec, path: Path) -> None:
    with av.open(str(path), "w") as container:
        video = container.add_stream(spec.video_codec, rate=spec.fps)
        # add_stream can return any kind of stream; this check tells pyright it is video.
        assert isinstance(video, av.VideoStream)
        video.cctx.width = spec.width
        video.cctx.height = spec.height
        video.cctx.pix_fmt = spec.pixel_format
        audio = None
        if spec.audio_channels:
            layout = "mono" if spec.audio_channels == 1 else "stereo"
            audio = container.add_stream("aac", rate=spec.sample_rate, layout=layout)
            assert isinstance(audio, av.AudioStream)

        _write_video(container, video, spec)
        if audio is not None:
            _write_audio(container, audio, spec)


def _write_video(container: OutputContainer, stream: av.VideoStream, spec: ClipSpec) -> None:
    tick = 1 / spec.fps  # one frame, as an exact Fraction of a second
    first = round(spec.start * spec.fps)  # the shift, counted in frames
    picture = np.zeros((spec.height, spec.width, 3), dtype=np.uint8)
    for index in spec.frame_numbers():
        picture[:, :, 0] = index * 8 % 256  # red rises with the frame number
        frame = av.VideoFrame.from_ndarray(picture, format="rgb24")
        frame.pts = first + index
        frame.time_base = tick
        for packet in stream.encode(frame):
            container.mux(packet)
    for packet in stream.encode():  # flush: the encoder may still hold frames back
        container.mux(packet)


def _write_audio(container: OutputContainer, stream: av.AudioStream, spec: ClipSpec) -> None:
    first = round(spec.start * spec.sample_rate)
    layout = "mono" if spec.audio_channels == 1 else "stereo"
    wave = np.sin(2 * np.pi * 440 * np.arange(AAC_BLOCK) / spec.sample_rate).astype(np.float32)
    samples = np.tile(wave, (spec.audio_channels, 1))  # one row per channel
    for index in range(spec.seconds * spec.sample_rate // AAC_BLOCK):
        frame = av.AudioFrame.from_ndarray(samples, format="fltp", layout=layout)
        frame.sample_rate = spec.sample_rate
        frame.pts = first + index * AAC_BLOCK
        frame.time_base = Fraction(1, spec.sample_rate)
        for packet in stream.encode(frame):
            container.mux(packet)
    for packet in stream.encode():
        container.mux(packet)
