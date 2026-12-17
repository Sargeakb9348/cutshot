# cutshot (working name)

A personal desktop tool that takes raw volleyball footage, removes the dead time
between rallies, and hands a ready-made timeline to DaVinci Resolve. Kyle may sell
it someday, so nothing should be tied to one camera, gym or filming habit.

"cutshot" is a placeholder name. A broader brand (one that could also cover stats)
comes later; note that "Shotcut" is an existing video editor, so expect a rename
before any sale.

This file is the source of truth for product and design decisions. A separate
product brief will be written once there is a finished product.

**Goal:** automate the two slowest editing jobs, cutting dead time and fixing color
under poor gym lighting (color comes after v1), so a match is nearly ready to post
after a quick review. Kyle is the first user, on Kyle's own league and tournament games.
In Resolve, Kyle reviews the flags, adds titles or music, and exports.

## How to work with Kyle

- **Kyle makes the design and architecture decisions.** Before writing code that
  commits to a design (a file format, a library, a project layout, a data model),
  lay out the realistic options with their trade-offs and a recommendation, then
  let Kyle choose. Don't just hand over finished code.
- Work through decisions one or two at a time, not as a long list.
- Kyle is a mid-level **Java** developer and is rusty in **Python**. When writing
  Python, explain idioms that differ from Java (packaging and virtual environments,
  dataclasses, type hints, context managers, comprehensions, how imports work, etc.)
  and compare with the Java equivalent where it helps.
- Kyle reviews all code. Keep changes small and reviewable, one concern per PR.

## Guiding principles

1. **Never lose a point.** Extra dead time is acceptable; a missing rally is not.
   When unsure, keep the footage.
2. **Show uncertainty.** Flag what the tool is unsure about instead of hiding it.
3. **Simple methods first.** Sound and motion analysis before AI models; add AI
   only where the simple approach fails.
4. **Runs locally.** No cloud, no uploads, nothing that breaks when an outside
   service changes.
5. **Not tied to one setup.** Any angle, any gym, settings adjustable. Kyle's own setup
   is the first test case, not the target. Never assume a camera, frame rate,
   resolution, codec, bit depth, audio track, GPU or filming habit; read what is needed
   from each file, and make the rest a setting.

## Footage

This section describes **Kyle's** footage, the first test case. Other people's will
differ, so none of it is a requirement the tool may rely on.

- Kyle's camera: DJI Osmo Action 4 on a tripod. Weak in low light (grainy, dim).
- One file per set; a tournament can be 9 to 12 sets. Order files by creation time.
- Kyle's files are usually 1080p at about 60 fps (sometimes higher resolution), H.265.
  Other people's may use any codec, resolution or frame rate (including variable frame
  rate) and may have no audio.
- Position: usually behind the baseline, sometimes at an angle. The camera moves to
  Kyle's side each set, so treat every file as a new camera position. Detection
  must not depend on one angle or on finding court lines.
- The tripod can get bumped or knocked over mid-set and is put back roughly where
  it was. Detection must notice camera moves, re-adapt, and flag them.
- White balance is sometimes auto, sometimes locked; it can drift within a file.
- Long sets are rarely split across files (auto-join is low priority).

## Version 1 scope

The priority is one timeline per match with the dead time removed.

Scope rule: v1's **code** must not hard-code Kyle's setup (cheap to do now, costly to
retrofit). v1's **testing and claims** are limited to what we can check: Kyle's footage
plus generated clips that vary camera properties. Other cameras are added as sample
footage becomes available.

- **Import and organize:** order set files by creation time; suggest match
  grouping from gaps between recordings, Kyle confirms.
- **Rally detection:** on-court motion is the primary signal; sound only supports.
  Whistles are unreliable (neighboring courts at tournaments, none in
  un-officiated games). Before analysis the user picks a game type
  (officiated / officiated tournament / un-officiated) that sets how much sound
  is trusted (Kyle's idea, not final).
- **Replays:** keep both the original and the replayed point.
- **Padding:** lead-in of 2 s before serve contact by default (adjustable). After
  the point, extend while celebration movement continues by default, or use a
  fixed hard limit (adjustable).
- **Confidence flags:** score each rally; flag low-confidence rallies, suspicious
  gaps that might hide a missed rally, and camera moves.
- **Color:** NOT done by the tool in v1. Coloring happens in Resolve. At most, an
  optional suggested correction (a LUT per file) and a flag when white balance drifts.
- **Settings:** lead-in, celebration length, detection sensitivity and game type
  are all user-adjustable.

### Output to DaVinci Resolve

- Target: **free** DaVinci Resolve on Windows. v1 must not need Resolve Studio.
- The tool exports a timeline file Resolve imports. Cuts point back to the
  original files: **no re-encoding**.
- Markers flag what needs review (e.g. red = low-confidence rally, yellow =
  possible missed rally). **Marker colors must survive the import.**
- Default: all sets of a match joined into one timeline, with an empty gap between
  sets (~5 s, adjustable) and a marker where Kyle adds a "Set N" title in Resolve.
  One timeline per set is an optional mode.
- Timeline format: **OTIO** (`.otio`, written with `opentimelineio`), chosen by the
  first export test on free Resolve 21.2.2 (2026-12-16, generated clips).
  - Survived import: frame-exact cuts, gaps, marker colors and names, timeline markers.
  - Clip colors do not survive, so flags are **markers at the start of the clip**
    (full-length markers were too faint to read over the picture).
  - Audio needs Resolve's own metadata (track `Audio Type`, clip `Channels` and
    `Link Group ID`); without it, mono audio played in the left ear only.
  - Real DJI file (2026-12-16, temporary NVIDIA PC): frame-exact cuts, good audio, no
    stutter in playback.
  - Cut positions count from the file's start timecode, not from zero. DJI writes that
    timecode at 29.97 (half the video rate): parse it at 29.97 and double the frames.
    Work out how to detect this from the file, not by camera brand; other cameras are
    untested.
  - Not yet checked on the main AMD PC.
- Measured on the Action 4 (one 1080p file, Normal color): 59.94 fps (not 60), H.265
  10-bit, stereo audio. Read frame rate, bit depth and channels from each file.

### v1 success bar

On 2 or 3 hand-marked test sets from different gyms and angles: zero missed
rallies, 70 to 80% of dead time removed, under 10 minutes of review per match.

## Tech stack (agreed)

- **Python** for v1, command line first (no UI yet). Chosen partly for its video,
  audio and AI libraries.
- **FFmpeg** for decoding, through **PyAV** (`av`), chosen over running the `ffmpeg`
  program (2026-12-17). Reason: every frame carries its own timestamp, so variable
  frame rate recordings from any camera don't drift between audio and picture. Kyle
  also wants to learn it. Keep PyAV code in one module (decided 2026-12-17):
  - Plain functions, each opening the file itself: `probe(path)`, `video_frames(path)`,
    `audio_blocks(path)`. No class for an open file and no start/end range arguments yet;
    add them when a step needs to jump to a spot (for example a later AI review).
  - Frames leave the module as our own `VideoFrame`: exact time as a `Fraction` of
    seconds, plus a numpy array. The caller chooses size and grayscale or color. No
    PyAV types outside this module. Needs `numpy` as a dependency.
  - Time stays an exact `Fraction` (or integer ticks); floats are for printing only.
  - Match audio to video by timestamp, never by counting frames or blocks; read each
    stream's start time instead of assuming zero.
  - Before any sale: the official PyAV wheels reportedly include GPL x264/x265 (not
    verified), so an LGPL build may be needed. H.265 patent licensing needs a lawyer.
  - Not yet tested: AMD hardware decoding through PyAV, and how Resolve places cuts
    in a variable frame rate file.
- The desktop UI language (Python or Java) is decided later, once detection works.
- Kyle's machine (an example, not a requirement): Windows, AMD Ryzen CPU, AMD Radeon RX 9070 XT GPU, ~32 GB RAM.
  AMD GPU means **no CUDA**: for any later AI, plan on ONNX Runtime with DirectML.
  FFmpeg can hardware-decode H.265 on this GPU.
- Decode on the CPU by default so it works on any machine; GPU decoding is an optional
  speedup with a fallback. Any later AI should run on whatever GPU the user has (ONNX
  Runtime with DirectML covers AMD, NVIDIA and Intel on Windows).
- v1 targets Windows and free Resolve; avoid Windows-only code where it is easy to.
- Tests build their clips with PyAV inside the test: no system `ffmpeg`, no real
  footage. They run over clips that vary codec, bit depth, frame rate, audio layout and
  start time, and a case skips cleanly if the PyAV build lacks its encoder.
- Free Resolve on Windows likely software-decodes H.265, so playback may stutter;
  proxies are the fallback.
- Project setup: uv for Python, dependencies and the lock file; `src/` layout; Python 3.13;
  pytest; ruff for lint and format; pyright in `standard` mode. IDE: PyCharm.
- Not decided yet: command-line library (`argparse` is a placeholder),
  CI. Ask Kyle.

## Later (not v1)

Rendering inside the tool, color inside the tool (per-gym profiles), noise
reduction, highlights mode, batch processing of a whole tournament, score
tracking, a built-in review screen. D-Log M is on hold (no Studio noise reduction).
Tracking players by jersey number and classifying plays (kills, aces, blocks) is
hard and probably not worth it early.

Rendering inside the tool is mainly for future customers who don't own an editor;
the detection engine stays the same and only the last step changes.

Open question: what else gets added in Resolve after cutting (music, score
overlays), and should the tool eventually do any of it?
