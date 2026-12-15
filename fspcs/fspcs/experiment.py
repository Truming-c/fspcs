"""Create a reproducible record before work begins, including failed runs."""

from datetime import datetime
import hashlib
from importlib import metadata
import json
from pathlib import Path
import shlex
import sys
import time
import traceback
from zoneinfo import ZoneInfo

PROJECT = Path(__file__).resolve().parents[1]


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, data):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2, default=str) +
                         "\n",
                         encoding="utf-8")
    temporary.replace(path)


def now():
    return datetime.now(ZoneInfo("Asia/Shanghai"))


class Tee:

    def __init__(self, terminal, log):
        self.terminal, self.log = terminal, log

    def write(self, value):
        self.terminal.write(value)
        self.log.write(value)
        self.log.flush()
        return len(value)

    def flush(self):
        self.terminal.flush()
        self.log.flush()


class Experiment:

    def __init__(self, name, args, purpose):
        self.path = PROJECT / "experiments" / f"{name}_{now():%Y%m%d_%H%M%S_%f}"
        self.path.mkdir(parents=True, exist_ok=False)
        sources = sorted(
            (PROJECT / "fspcs").glob("*.py")) + sorted(PROJECT.glob("*.py"))
        versions = {}
        for package in ("numpy", "scipy", "torch", "plyfile", "flash-attn",
                        "spconv-cu124", "spconv-cu120"):
            try:
                versions[package] = metadata.version(package)
            except metadata.PackageNotFoundError:
                pass
        self.record = {
            "status":
            "running",
            "purpose":
            purpose,
            "started_at":
            now().isoformat(),
            "command":
            shlex.join(
                [sys.executable,
                 str(Path(sys.argv[0]).resolve()), *sys.argv[1:]]),
            "cwd":
            str(Path.cwd()),
            "python":
            sys.executable,
            "python_version":
            sys.version,
            "dependencies":
            versions,
            "config":
            vars(args),
            "source_sha256": {
                str(p.relative_to(PROJECT)): sha256(p)
                for p in sources
            },
            "protocol":
            "Category-held-out few-shot point cloud segmentation",
            "pretraining":
            "Utonia pretraining includes S3DIS and ScanNet. Exact scene coverage is unverified.",
            "weights":
            None,
            "training":
            None,
            "metrics":
            None,
        }
        self.tick = time.monotonic()
        self.flush()

    def flush(self):
        write_json(self.path / "record.json", self.record)
        (self.path / "record.md").write_text(
            f"# {self.path.name}\n\n"
            "Run configuration and results. The console output is saved in console.log.\n\n"
            f"```json\n{json.dumps(self.record, ensure_ascii=False, indent=2, default=str)}\n```\n",
            encoding="utf-8",
        )

    def update(self, **values):
        self.record.update(values)
        self.flush()

    def __enter__(self):
        self.log = (self.path / "console.log").open("a", encoding="utf-8", buffering=1)
        self.stdout, self.stderr = sys.stdout, sys.stderr
        sys.stdout, sys.stderr = Tee(self.stdout, self.log), Tee(self.stderr, self.log)
        print(f"Run directory: {self.path}", flush=True)
        return self

    def __exit__(self, kind, error, tb):
        if error is not None:
            traceback.print_exception(kind, error, tb)
        self.record.update(
            status="completed" if error is None else
            ("interrupted" if isinstance(error, KeyboardInterrupt) else "failed"),
            finished_at=now().isoformat(),
            elapsed_seconds=round(time.monotonic() - self.tick, 3),
            exit_code=0 if error is None else
            (130 if isinstance(error, KeyboardInterrupt) else 1),
        )
        if error is not None:
            self.record["error"] = "".join(traceback.format_exception(kind, error, tb))
        self.flush()
        sys.stdout, sys.stderr = self.stdout, self.stderr
        self.log.close()
        return False
