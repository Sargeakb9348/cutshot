"""Builds small test video files with PyAV, so tests need no system ffmpeg and no real footage."""

from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import av
import numpy as np
from av.container import OutputContainer
from av.error import FFmpegError

SAMPLE_RATE = 48000
AAC_BLOCK = 1024  # samples per audio block that the AAC encoder takes


@dataclass(frozen=True)
class ClipSpec:
    """What a test clip should look like. Defaults are a short, tiny, silent clip."""

    name: str
    video_codec: str
    pixel_format: str
    fps: Fraction
    audio_channels: int = 0  # 0 means no audio track at all
    start: Fraction = Fraction(0)  # seconds the first frame and sound are shifted by
    suffix: str = ".mp4"
    seconds: int = 1
    width: int = 320
    height: int = 240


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
            audio = container.add_stream("aac", rate=SAMPLE_RATE, layout=layout)
            assert isinstance(audio, av.AudioStream)

        _write_video(container, video, spec)
        if audio is not None:
            _write_audio(container, audio, spec)


def _write_video(container: OutputContainer, stream: av.VideoStream, spec: ClipSpec) -> None:
    tick = 1 / spec.fps  # one frame, as an exact Fraction of a second
    first = round(spec.start * spec.fps)  # the shift, counted in frames
    picture = np.zeros((spec.height, spec.width, 3), dtype=np.uint8)
    for index in range(round(spec.seconds * spec.fps)):
        picture[:, :, 0] = index % 256  # a changing picture, so frames are not all identical
        frame = av.VideoFrame.from_ndarray(picture, format="rgb24")
        frame.pts = first + index
        frame.time_base = tick
        for packet in stream.encode(frame):
            container.mux(packet)
    for packet in stream.encode():  # flush: the encoder may still hold frames back
        container.mux(packet)


def _write_audio(container: OutputContainer, stream: av.AudioStream, spec: ClipSpec) -> None:
    first = round(spec.start * SAMPLE_RATE)
    layout = "mono" if spec.audio_channels == 1 else "stereo"
    wave = np.sin(2 * np.pi * 440 * np.arange(AAC_BLOCK) / SAMPLE_RATE).astype(np.float32)
    samples = np.tile(wave, (spec.audio_channels, 1))  # one row per channel
    for index in range(spec.seconds * SAMPLE_RATE // AAC_BLOCK):
        frame = av.AudioFrame.from_ndarray(samples, format="fltp", layout=layout)
        frame.sample_rate = SAMPLE_RATE
        frame.pts = first + index * AAC_BLOCK
        frame.time_base = Fraction(1, SAMPLE_RATE)
        for packet in stream.encode(frame):
            container.mux(packet)
    for packet in stream.encode():
        container.mux(packet)
