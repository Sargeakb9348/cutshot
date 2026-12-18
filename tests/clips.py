"""Builds small test video files with PyAV, so tests need no system ffmpeg and no real footage."""

import re
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import av
import numpy as np
from av.container import OutputContainer
from av.error import FFmpegError
from av.stream import Disposition

DEFAULT_SAMPLE_RATE = 48000
AAC_BLOCK = 1024  # samples per audio block that the AAC encoder takes
# PyAV names a channel arrangement, not just a count. These are the ones the tests use.
LAYOUTS = {1: "mono", 2: "stereo", 6: "5.1"}


@dataclass(frozen=True)
class ClipSpec:
    """What a test clip should look like. Defaults are a short, tiny, silent clip."""

    name: str
    video_codec: str
    pixel_format: str
    fps: Fraction
    audio_channels: int = 0  # 0 means no audio track at all
    sample_rate: int = DEFAULT_SAMPLE_RATE  # audio samples per second; cameras differ
    # Seconds the first frame is shifted by. The sound shifts too, unless audio_start is set.
    start: Fraction = Fraction(0)
    audio_start: Fraction | None = None  # where the sound starts; None means same as `start`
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

    @property
    def bit_depth(self) -> int:
        """Bits per color value, read off the pixel format name: yuv420p10le is 10, yuv420p is 8."""
        match = re.search(r"(\d+)(?:le|be)$", self.pixel_format)
        return int(match.group(1)) if match else 8

    @property
    def sound_start(self) -> Fraction:
        return self.start if self.audio_start is None else self.audio_start

    def end(self) -> Fraction:
        """When the last picture or sound ends, in seconds from time zero."""
        ends = [self.start + self.seconds]
        if self.audio_channels:
            ends.append(self.sound_start + self.seconds)
        return max(ends)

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
            audio = container.add_stream(
                "aac", rate=spec.sample_rate, layout=LAYOUTS[spec.audio_channels]
            )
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
    first = round(spec.sound_start * spec.sample_rate)
    layout = LAYOUTS[spec.audio_channels]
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


def _tiny_picture_frame(width: int, height: int, number: int) -> av.VideoFrame:
    frame = av.VideoFrame.from_ndarray(np.zeros((height, width, 3), dtype=np.uint8), format="rgb24")
    frame.pts = number
    return frame


def make_cover_art_clip(path: Path) -> None:
    """A 320x240 clip that also holds a 64x48 cover picture, stored as a one-frame video track.

    The cover is written first, so a reader that picks "the first video track" gets it wrong.
    """
    with av.open(str(path), "w") as container:
        cover = container.add_stream("mjpeg", rate=1)
        assert isinstance(cover, av.VideoStream)
        cover.cctx.width, cover.cctx.height, cover.cctx.pix_fmt = 64, 48, "yuvj420p"
        cover.disposition = Disposition.attached_pic
        video = container.add_stream("mpeg4", rate=25)
        assert isinstance(video, av.VideoStream)
        video.cctx.width, video.cctx.height, video.cctx.pix_fmt = 320, 240, "yuv420p"
        for packet in [*cover.encode(_tiny_picture_frame(64, 48, 0)), *cover.encode()]:
            container.mux(packet)
        for number in range(25):
            for packet in video.encode(_tiny_picture_frame(320, 240, number)):
                container.mux(packet)
        for packet in video.encode():
            container.mux(packet)


def make_two_audio_track_clip(path: Path) -> None:
    """A one-second clip with mono 48 kHz sound first and stereo 44.1 kHz sound marked default."""
    with av.open(str(path), "w") as container:
        video = container.add_stream("mpeg4", rate=25)
        assert isinstance(video, av.VideoStream)
        video.cctx.width, video.cctx.height, video.cctx.pix_fmt = 320, 240, "yuv420p"
        # Every stream must exist before the first packet is written, so create both first.
        tracks = [(1, 48000, Disposition(0)), (2, 44100, Disposition.default)]
        streams: list[tuple[av.AudioStream, int, int]] = []
        for channels, rate, disposition in tracks:
            stream = container.add_stream("aac", rate=rate, layout=LAYOUTS[channels])
            assert isinstance(stream, av.AudioStream)
            stream.disposition = disposition
            streams.append((stream, channels, rate))
        for stream, channels, rate in streams:
            silence = np.zeros((channels, AAC_BLOCK), dtype=np.float32)
            for index in range(rate // AAC_BLOCK):
                frame = av.AudioFrame.from_ndarray(silence, format="fltp", layout=LAYOUTS[channels])
                frame.sample_rate = rate
                frame.pts = index * AAC_BLOCK
                frame.time_base = Fraction(1, rate)
                for packet in stream.encode(frame):
                    container.mux(packet)
            for packet in stream.encode():
                container.mux(packet)
        for number in range(25):
            for packet in video.encode(_tiny_picture_frame(320, 240, number)):
                container.mux(packet)
        for packet in video.encode():
            container.mux(packet)


def make_audio_only_file(path: Path) -> None:
    """A short WAV file: sound and no video track at all."""
    with av.open(str(path), "w") as container:
        stream = container.add_stream("pcm_s16le", rate=DEFAULT_SAMPLE_RATE, layout="mono")
        assert isinstance(stream, av.AudioStream)
        frame = av.AudioFrame.from_ndarray(
            np.zeros((1, AAC_BLOCK), dtype=np.int16), format="s16", layout="mono"
        )
        frame.sample_rate = DEFAULT_SAMPLE_RATE
        for packet in [*stream.encode(frame), *stream.encode()]:
            container.mux(packet)
