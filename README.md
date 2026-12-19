# cutshot (working name)

Removes the dead time from volleyball footage and builds a DaVinci Resolve timeline.

## Setup (Windows)

```
winget install --id astral-sh.uv -e
uv sync
```

`uv sync` downloads Python if needed, creates `.venv` and installs the project into it.

## Run and check

```
uv run cutshot --version
uv run pytest
uv run ruff check
uv run ruff format --check
uv run pyright
```

## PyCharm

Run `uv sync` first, then under Settings > Python > Interpreter add the existing
interpreter `.venv\Scripts\python.exe`.

## Developing in WSL2

Windows is still the target for v1: the tool must run on Windows with free DaVinci
Resolve. WSL2 is only a development environment, used so Claude Code can run in its
sandbox. Keep code portable (use `pathlib`, no Linux-only calls) so both work.

```
curl -LsSf https://astral.sh/uv/install.sh | sh
uv sync
```

The commands under "Run and check" are the same in WSL.

- **Keep the repo in the Linux filesystem** (`~/projects/cutshot`), not under `/mnt/c`.
  Git and `uv` are much slower on the Windows drive.
- **Use one clone per OS.** `uv sync` makes a `.venv` for the OS it runs on (Linux uses
  `.venv/bin`, Windows uses `.venv\Scripts`), so a Windows checkout and a WSL checkout
  must be separate folders. Share work through git (push from WSL, pull on Windows).
- **PyCharm on Windows, repo in WSL:** open the project through
  `\\wsl.localhost\<distro>\home\<user>\projects\cutshot`, then add the existing
  interpreter `.venv/bin/python` as a WSL interpreter.
- **Footage is not in git** (`*.mp4` is ignored). Copy test clips into the WSL
  filesystem for timing tests; reads from `/mnt/c` are slow and skew decode speed.
- **Still verify on Windows:** hardware decoding, Windows paths, and importing the
  timeline into Resolve cannot be checked from WSL.
