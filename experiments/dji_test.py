"""Throwaway test: do cuts in a real DJI file land correctly in DaVinci Resolve?

Run with:  uv run python experiments/dji_test.py
"""

from pathlib import Path

import opentimelineio as otio

HERE = Path(__file__).parent
SOURCE = HERE / "media" / "DJI_20261216202855_0064_D.MP4"
OUTPUT = HERE / "out" / "7_dji_cuts.otio"

# Copied by hand from ffprobe for this one file. The real tool has to read them from each file.
FPS = 60000 / 1001  # "59.94"
TIMECODE = "16:31:32;26"
TOTAL_FRAMES = 2422


def span(start: float, length: float) -> otio.opentime.TimeRange:
    return otio.opentime.TimeRange(
        otio.opentime.RationalTime(start, FPS), otio.opentime.RationalTime(length, FPS)
    )


def file_start_frame() -> float:
    """The frame number Resolve gives the file's first frame.

    DJI writes timecode at half the video's frame rate (29.97), so read it at that rate
    and double it. Reading it at 59.94 lands 26 frames early on this file.
    """
    return otio.opentime.from_timecode(TIMECODE, FPS / 2).value * 2


def clip(start: float, length: int, channels: int | None = None) -> otio.schema.Clip:
    """A cut; `start` counts from the beginning of the file. Audio clips pass `channels`."""
    media = otio.schema.ExternalReference(
        target_url=SOURCE.as_uri(),
        available_range=span(file_start_frame(), TOTAL_FRAMES),
    )
    resolve: dict = {}
    if channels:
        # A list comprehension: builds the list in one expression, like a Java stream + toList().
        resolve["Channels"] = [
            {"Source Channel ID": i, "Source Track ID": 0} for i in range(channels)
        ]
    return otio.schema.Clip(
        name=SOURCE.name,
        media_reference=media,
        source_range=span(file_start_frame() + start, length),
        metadata={"Resolve_OTIO": resolve},
    )


def main() -> None:
    # (first frame in the file, length in frames, marker name, marker color)
    cuts = [
        (300, 300, "High confidence", otio.schema.MarkerColor.GREEN),
        (900, 420, "Low confidence", otio.schema.MarkerColor.RED),
        (1680, 300, "Medium confidence", otio.schema.MarkerColor.YELLOW),
    ]
    video = otio.schema.Track(name="Video 1", kind=otio.schema.TrackKind.Video)
    audio = otio.schema.Track(name="Audio 1", kind=otio.schema.TrackKind.Audio)
    audio.metadata["Resolve_OTIO"] = {"Audio Type": "Stereo"}

    for link_id, (start, length, name, color) in enumerate(cuts, start=1):
        picture, sound = clip(start, length), clip(start, length, channels=2)
        for part in (picture, sound):
            part.metadata["Resolve_OTIO"]["Link Group ID"] = link_id
        at_start = span(file_start_frame() + start, 1)
        picture.markers.append(otio.schema.Marker(name=name, color=color, marked_range=at_start))
        video.append(picture)
        audio.append(sound)
        # f-string: {...} inside the text is evaluated, like a formatted String in Java.
        first_frame = otio.opentime.to_timecode(at_start.start_time, FPS)
        print(f"cut {link_id}: first frame should read {first_frame}")

    timeline = otio.schema.Timeline(name="cutshot DJI test", tracks=[video, audio])
    timeline.global_start_time = otio.opentime.from_timecode("01:00:00;00", FPS)
    otio.adapters.write_to_file(timeline, str(OUTPUT))
    print(f"wrote {OUTPUT.name}")


if __name__ == "__main__":
    main()
