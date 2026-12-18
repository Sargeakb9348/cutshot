import pytest

from cutshot import __version__
from cutshot.cli import main


def test_version_flag_prints_version(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exit_info:
        main(["--version"])

    assert exit_info.value.code == 0
    assert capsys.readouterr().out == f"cutshot {__version__}\n"


def test_unknown_argument_exits_with_code_2_and_prints_usage(
    capsys: pytest.CaptureFixture[str],
) -> None:
    # argparse reports a bad command line itself: usage and the problem on stderr, exit code 2.
    with pytest.raises(SystemExit) as exit_info:
        main(["--no-such-option"])

    assert exit_info.value.code == 2
    error = capsys.readouterr().err
    assert "usage: cutshot" in error
    assert "--no-such-option" in error


def test_help_flag_exits_with_code_0_and_describes_the_tool(
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(SystemExit) as exit_info:
        main(["--help"])

    assert exit_info.value.code == 0
    output = capsys.readouterr().out
    assert "usage: cutshot" in output
    assert "dead time" in output


def test_running_with_no_arguments_does_nothing_yet(capsys: pytest.CaptureFixture[str]) -> None:
    # main() has no commands yet; this pins that it neither fails nor prints anything, so the
    # test will need updating when the first command is added.
    main([])

    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err == ""
