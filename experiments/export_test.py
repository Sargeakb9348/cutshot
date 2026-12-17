"""Throwaway test: which timeline format keeps cuts and marker colors in DaVinci Resolve?

Run with:  uv run --group experiments python experiments/export_test.py
"""

import copy
from pathlib import Path

import opentimelineio as otio

HERE = Path(__file__).parent  # pathlib's "/" below joins paths, like Path.resolve() in Java
MEDIA = HERE / "media"
OUT = HERE / "out"
FPS = 60
GAP_SECONDS = 5

# Java would call these enum constants; OTIO defines them as plain strings.
RED = otio.schema.MarkerColor.RED
YELLOW = otio.schema.MarkerColor.YELLOW
GREEN = otio.schema.MarkerColor.GREEN
BLUE = otio.schema.MarkerColor.BLUE


def frames(count: int) -> otio.opentime.RationalTime:
    """A time expressed as a frame number at 60 fps (exact, no float seconds)."""
    return otio.opentime.RationalTime(count, FPS)


def span(start: int, length: int) -> otio.opentime.TimeRange:
    return otio.opentime.TimeRange(frames(start), frames(length))


def rally(name: str, file: str, start: int, length: int) -> otio.schema.Clip:
    """One kept piece of a source file. Nothing is re-encoded, it only points at the file."""
    media = otio.schema.ExternalReference(
        target_url=(MEDIA / file).as_uri(),
        available_range=span(0, 30 * FPS),
    )
    media.name = file
    return otio.schema.Clip(
        name=file,
        media_reference=media,
        source_range=span(start, length),
        metadata={"cutshot": {"rally": name}},
    )


def marker(name: str, color: str, at: int) -> otio.schema.Marker:
    return otio.schema.Marker(name=name, color=color, marked_range=span(at, 1))


def build_timeline() -> otio.schema.Timeline:
    a = rally("A", "set1.mp4", 300, 300)
    b = rally("B", "set1.mp4", 900, 420)
    c = rally("C", "set2.mp4", 600, 300)

    # A marker on a clip is positioned in the source file's time, not the timeline's.
    b.markers.append(marker("Possible missed rally before this", YELLOW, 900))
    b.markers.append(marker("Low confidence", RED, 1020))
    c.markers.append(marker("Set 2", GREEN, 600))

    # Clip color: the OTIO field plus the key Resolve uses in its own metadata.
    b.color = otio.core.Color.ORANGE
    b.metadata["Resolve_OTIO"] = {"Clip Color": "Orange"}

    gap = otio.schema.Gap(source_range=span(0, GAP_SECONDS * FPS))
    video = otio.schema.Track(name="Video 1", kind=otio.schema.TrackKind.Video)
    video.extend([a, b, gap, c])

    # The audio track is a copy of the video cuts, minus the markers and color.
    audio = copy.deepcopy(video)
    audio.name = "Audio 1"
    audio.kind = otio.schema.TrackKind.Audio
    for clip in audio.find_clips():
        clip.markers.clear()
        clip.color = None
        clip.metadata.clear()

    # Copied from a timeline Resolve exported itself. Without these, mono audio only reached
    # the left ear. The test clips are mono; real footage will need its channels looked up.
    audio.metadata["Resolve_OTIO"] = {"Audio Type": "Mono"}
    # zip() walks both lists in step, like one Java loop indexing two lists.
    pairs = zip(video.find_clips(), audio.find_clips(), strict=True)
    for link_id, (picture, sound) in enumerate(pairs, start=1):
        # setdefault is Java's computeIfAbsent: it keeps the clip color set above.
        picture.metadata.setdefault("Resolve_OTIO", {})["Link Group ID"] = link_id
        sound.metadata["Resolve_OTIO"] = {
            "Channels": [{"Source Channel ID": 0, "Source Track ID": 0}],
            "Link Group ID": link_id,
        }

    timeline = otio.schema.Timeline(name="cutshot export test", tracks=[video, audio])
    timeline.global_start_time = frames(3600 * FPS)  # Resolve's usual 01:00:00:00 start
    # One marker on the timeline itself, to compare with the markers on clips.
    timeline.tracks.markers.append(marker("Timeline marker", BLUE, 120))
    return timeline


def timecode(position: otio.opentime.RationalTime) -> str:
    return otio.opentime.to_timecode(position, FPS)


def marker_edl(timeline: otio.schema.Timeline, start: otio.opentime.RationalTime) -> str:
    """Markers only, for Resolve's "Timelines > Import > Timeline Markers from EDL".

    UNVERIFIED syntax: compare with a marker EDL exported from Resolve itself.
    """
    found = [(start + m.marked_range.start_time, m) for m in timeline.tracks.markers]
    for clip in timeline.video_tracks()[0].find_clips():
        clip_start = start + clip.range_in_parent().start_time
        for m in clip.markers:
            offset = m.marked_range.start_time - clip.source_range.start_time
            found.append((clip_start + offset, m))

    lines = [f"TITLE: {timeline.name}", "FCM: NON-DROP FRAME", ""]
    ordered = sorted(found, key=lambda pair: pair[0])  # lambda: like Java's (pair) -> ...
    for number, (position, m) in enumerate(ordered, start=1):
        tc_in, tc_out = timecode(position), timecode(position + frames(1))
        lines.append(f"{number:03}  001      V     C        {tc_in} {tc_out} {tc_in} {tc_out}")
        lines.append(f" |C:ResolveColor{m.color.title()} |M:{m.name} |D:1")
        lines.append("")
    return "\n".join(lines)


def without_markers(timeline: otio.schema.Timeline) -> otio.schema.Timeline:
    clean = copy.deepcopy(timeline)
    clean.name = "cutshot export test (no markers)"
    clean.tracks.markers.clear()
    for clip in clean.find_clips():
        clip.markers.clear()
    return clean


def with_duration_markers(timeline: otio.schema.Timeline) -> otio.schema.Timeline:
    """One marker as long as each rally, so its color shows along the whole clip."""
    result = without_markers(timeline)
    result.name = "cutshot export test (duration markers)"
    levels = [("High confidence", GREEN), ("Low confidence", RED), ("Medium confidence", YELLOW)]
    for clip, (name, color) in zip(result.video_tracks()[0].find_clips(), levels, strict=True):
        length = clip.source_range.duration
        marked = otio.opentime.TimeRange(clip.source_range.start_time, length)
        clip.markers.append(otio.schema.Marker(name=name, color=color, marked_range=marked))
    return result


def main() -> None:
    OUT.mkdir(exist_ok=True)
    timeline = build_timeline()

    # The adapters edit what they are given, so each one gets its own copy.
    outputs = {
        "1_native.otio": ("otio_json", timeline),
        "2_fcpxml.fcpxml": ("fcpx_xml", timeline),
        "3_fcp7.xml": ("fcp_xml", timeline),
        "4_cuts.edl": ("cmx_3600", without_markers(timeline)),
        "5_no_markers.otio": ("otio_json", without_markers(timeline)),
        "6_duration_markers.otio": ("otio_json", with_duration_markers(timeline)),
    }
    for filename, (adapter, source) in outputs.items():
        try:
            otio.adapters.write_to_file(
                copy.deepcopy(source), str(OUT / filename), adapter_name=adapter
            )
            print(f"wrote {filename}")
        except Exception as error:  # throwaway script: report it and try the next format
            print(f"FAILED {filename}: {type(error).__name__}: {error}")

    # Use whichever file matches the start timecode Resolve shows for the imported timeline.
    for filename, start in {
        "markers_start_01h.edl": timeline.global_start_time,
        "markers_start_00h.edl": frames(0),
    }.items():
        (OUT / filename).write_text(marker_edl(timeline, start), encoding="utf-8")
        print(f"wrote {filename}")


# Python has no "public static void main"; this runs main() only when the file is executed.
if __name__ == "__main__":
    main()
