"""Learning script: what does PyAV tell us about a video file and its timestamps?

Run with:  uv run python experiments/timestamps.py

It reads a generated variable frame rate clip. Make it first (it is ignored by git).
This draws each frame's number, then drops every other frame between 2 s and 4 s:

ffmpeg -f lavfi -i testsrc2=size=1280x720:rate=60000/1001 \
  -f lavfi -i sine=frequency=440:sample_rate=48000 -t 6 \
  -vf "drawtext=fontfile='C\\:/Windows/Fonts/arial.ttf':text='%{n}':fontsize=72:fontcolor=white:box=1:boxcolor=black:x=20:y=20,select='lt(t,2)+gte(t,4)+not(mod(n,2))'" \
  -fps_mode vfr -c:v libx265 -pix_fmt yuv420p10le -c:a aac -ac 2 experiments/media/vfr.mp4
"""  # noqa: E501

from fractions import Fraction
from pathlib import Path

import av
from av.container import InputContainer

SOURCE = Path(__file__).parent / "media" / "vfr.mp4"
# The rate the clip was recorded at, kept as an exact fraction instead of 59.94005...
NOMINAL_FPS = Fraction(60000, 1001)


def main() -> None:
    # "with" is Java's try-with-resources: the file is closed when the block ends.
    # A "container" is the file itself (.mp4); it holds one or more "streams" (tracks).
    with av.open(str(SOURCE)) as container:
        for stream in container.streams:
            # codec_context can be None (Java's null), for example on a data track. pyright
            # makes us handle that before we ask for its name.
            codec = stream.codec_context.name if stream.codec_context else "unknown"
            print(f"stream {stream.index}: {stream.type}, codec {codec}")
            # The unit this stream counts time in, as an exact fraction of a second.
            print(f"  time_base   {stream.time_base}")
            print(f"  start_time  {stream.start_time}  (in time_base units)")
            print(f"  duration    {stream.duration}  (in time_base units)")
            print(f"  frames      {stream.frames}")

        video = container.streams.video[0]
        print(f"average video frame rate: {video.average_rate}")
        print_video_times(container)
        # Decoding the video read the file to the end, so jump back to the start.
        container.seek(0)
        print_audio_times(container)


def print_video_times(container: InputContainer) -> None:
    """Compare each frame's real time with the time guessed from its position."""
    print("\nframe     pts    real s   guessed s   gap s")
    # decode() is a generator: it hands over one frame at a time, like a Java Iterator,
    # so the whole video is never held in memory. enumerate() adds the 0, 1, 2... count.
    for index, frame in enumerate(container.decode(video=0)):
        if frame.pts is None or frame.time_base is None:
            raise ValueError(f"frame {index} has no timestamp")
        real = frame.pts * frame.time_base  # int * Fraction stays exact
        guessed = index / NOMINAL_FPS
        if index % 20 == 0:  # every 20th frame is enough to see the pattern
            # float() only for printing; cut positions must stay exact.
            gap = float(real - guessed)
            print(f"{index:5} {frame.pts:7} {float(real):9.3f} {float(guessed):11.3f} {gap:7.3f}")


def print_audio_times(container: InputContainer) -> None:
    """Audio comes in small blocks of samples, and each block has its own timestamp."""
    print("\nblock     pts  samples   start s     end s")
    # Set before the loop: if there were no audio, these names would otherwise not exist.
    count, end = 0, Fraction(0)
    for index, frame in enumerate(container.decode(audio=0)):
        if frame.pts is None or frame.time_base is None:
            raise ValueError(f"audio block {index} has no timestamp")
        start = frame.pts * frame.time_base
        # samples / sample_rate is how long this block of sound lasts.
        end = start + Fraction(frame.samples, frame.sample_rate)
        count = index + 1
        if index < 5:
            print(
                f"{index:5} {frame.pts:7} {frame.samples:8} {float(start):9.3f} {float(end):9.3f}"
            )
    print(f"{count} blocks, sound ends at {float(end):.3f} s")


if __name__ == "__main__":
    main()
