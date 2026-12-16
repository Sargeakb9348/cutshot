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
