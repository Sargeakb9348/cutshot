"""Score a rally detector against hand-marked rallies. Every experiment uses this one scorer.

Run with:  python experiments/rally_score.py LABELS.csv DURATION_SECONDS

A detector's answer is a list of `Span`s: the stretches of video it would keep. The labels are
used here, for grading, and nowhere in a detector.

Labels are whole seconds, so a rally marked 02:09 to 02:16 may really end at 02:16.9. Each rally is
therefore taken to run to the end of its last marked second, and a detector may be up to
TOLERANCE seconds short before the rally counts as clipped.

Run as a script, it checks itself on made-up answers and prints how much dead time a perfect
detector could remove with different amounts of padding.
"""

import argparse
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from rally_labels import Rally, load_rallies

TOLERANCE = 1.0  # seconds of a rally that may be cut before it counts as clipped
MISSED_BELOW = 0.5  # a rally with less than this share kept is missed, not just clipped


@dataclass(frozen=True)
class Span:
    """A stretch of video, in seconds. `end` is not included, like the end of a Java substring."""

    start: float
    end: float


@dataclass(frozen=True)
class Score:
    rallies: int
    missed: list[Rally]
    clipped: list[Rally]
    dead_removed: float  # share of the dead time that was cut, 0 to 1

    def report(self) -> str:
        lines = [
            f"{len(self.missed)} of {self.rallies} rallies missed, {len(self.clipped)} clipped, "
            f"{self.dead_removed:.0%} of dead time removed"
        ]
        for name, rallies in (("missed", self.missed), ("clipped", self.clipped)):
            if rallies:
                lines.append(f"  {name}: " + ", ".join(clock(r.start) for r in rallies))
        return "\n".join(lines)


def clock(seconds: float) -> str:
    """129.4 -> '2:09', to match what a video player shows."""
    return f"{int(seconds) // 60}:{int(seconds) % 60:02d}"


def rally_span(rally: Rally) -> Span:
    return Span(rally.start, rally.end + 1)


def tidy(spans: Sequence[Span], duration: float) -> list[Span]:
    """Sort, trim to the file and join overlapping spans, so no second is counted twice."""
    result: list[Span] = []
    for span in sorted(spans, key=lambda s: s.start):
        start, end = max(0.0, span.start), min(duration, span.end)
        if end <= start:
            continue
        if result and start <= result[-1].end:
            result[-1] = Span(result[-1].start, max(result[-1].end, end))
        else:
            result.append(Span(start, end))
    return result


def pad(spans: Sequence[Span], lead: float, tail: float) -> list[Span]:
    """Add lead-in before and tail after each span. Padding is separate from detection, so that
    two detectors can be compared with the same padding."""
    return [Span(s.start - lead, s.end + tail) for s in spans]


def overlap(span: Span, kept: Sequence[Span]) -> float:
    """Seconds of `span` that lie inside `kept` (which must be tidy)."""
    return sum(max(0.0, min(span.end, k.end) - max(span.start, k.start)) for k in kept)


def score(kept: Sequence[Span], rallies: Sequence[Rally], duration: float) -> Score:
    kept = tidy(kept, duration)
    missed: list[Rally] = []
    clipped: list[Rally] = []
    for rally in rallies:
        span = rally_span(rally)
        length = min(span.end, duration) - span.start
        found = overlap(span, kept)
        if found < MISSED_BELOW * length:
            missed.append(rally)
        elif length - found > TOLERANCE:
            clipped.append(rally)
    play = tidy([rally_span(r) for r in rallies], duration)
    play_seconds = sum(s.end - s.start for s in play)
    kept_seconds = sum(s.end - s.start for s in kept)
    kept_dead = kept_seconds - sum(overlap(s, kept) for s in play)
    dead_seconds = duration - play_seconds
    return Score(len(rallies), missed, clipped, 1 - kept_dead / dead_seconds)


def rank_score(signal: NDArray[np.float64], in_rally: NDArray[np.bool_]) -> float:
    """How well a signal tells rally seconds from dead ones, with no threshold chosen.

    Pick one rally second and one dead second at random: this is how often the rally second has
    the higher value (ties count half). 0.5 is a coin flip and 1.0 is perfect. Below 0.5, the
    signal is higher in dead time. (Its textbook name is AUC.)
    """
    rally, dead = signal[in_rally], signal[~in_rally]
    higher = (rally[:, None] > dead[None, :]).mean()
    ties = (rally[:, None] == dead[None, :]).mean()
    return float(higher + ties / 2)


def check_itself(rallies: Sequence[Rally], duration: float) -> None:
    """Made-up detector answers whose score is known in advance."""
    perfect = [rally_span(r) for r in rallies]

    everything = score([Span(0, duration)], rallies, duration)
    assert (everything.missed, everything.clipped) == ([], [])
    assert abs(everything.dead_removed) < 1e-9

    nothing = score([], rallies, duration)
    assert len(nothing.missed) == len(rallies) and nothing.dead_removed == 1

    exact = score(perfect, rallies, duration)
    assert (exact.missed, exact.clipped) == ([], []) and abs(exact.dead_removed - 1) < 1e-9

    one_gone = score(perfect[:3] + perfect[4:], rallies, duration)
    assert one_gone.missed == [rallies[3]] and one_gone.clipped == []

    longest = max(rallies, key=lambda r: r.end - r.start)
    late = [Span(s.start + 2, s.end) if s == rally_span(longest) else s for s in perfect]
    assert score(late, rallies, duration).clipped == [longest]

    flags = np.array([True, True, False, False])
    assert rank_score(np.array([3.0, 4.0, 1.0, 2.0]), flags) == 1.0
    assert rank_score(np.ones(4), flags) == 0.5


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("labels", type=Path)
    parser.add_argument("duration", type=float, help="length of the video in seconds")
    args = parser.parse_args()
    rallies = load_rallies(args.labels)

    check_itself(rallies, args.duration)
    print("self-check passed")
    print("most dead time a perfect detector could remove:")
    for lead, tail in ((2, 0), (2, 2), (2, 4)):
        kept = pad([rally_span(r) for r in rallies], lead, tail)
        print(f"  {lead} s before, {tail} s after: {score(kept, rallies, args.duration).report()}")


if __name__ == "__main__":
    main()
