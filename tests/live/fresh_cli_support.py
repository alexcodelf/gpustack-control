"""Fresh-run evidence for supervised CLI acceptance; never imports prior results.

This is test infrastructure, not a product workflow executor. Every service
operation runs the selected installed CLI. Unknown writes are not retried.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shlex
import subprocess
import tempfile
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit
from uuid import uuid4

# Retained commands that change Server state. Unit tests check this set
# against public_api_surface() and build_parser(), so a new or renamed write
# command fails there instead of slipping through as a read.
RETAINED_WRITE_COMMANDS = frozenset(
    {
        "deploy",
        "deploy apply",
        "models file-reset",
        "models scale",
        "models update",
        "models stop",
        "models restart",
        "models delete",
        "models rollout apply",
        "routes create",
        "routes update",
        "routes delete",
        "routes policy set",
        "route-targets update",
        "route-targets delete",
        "route-targets set-fallback",
        "api-keys create",
        "api-keys update",
        "api-keys delete",
        "access create",
        "workers update",
    }
)

# Commands that send real inference traffic through a route or plan.
INFERENCE_COMMANDS = frozenset(
    {
        "models smoke",
        "models benchmark",
        "models restore-verify",
        "models runtime verify",
    }
)


def inferred_effect(args: list[str]) -> str:
    """Return ``write``, ``inference`` or ``read`` for a CLI argument vector."""
    if len(args) >= 2 and args[0] == "deploy" and args[1] in {"plan", "evaluate"}:
        return "read"
    for length in (3, 2, 1):
        command = " ".join(args[:length])
        if command in RETAINED_WRITE_COMMANDS:
            return "write"
        if command in INFERENCE_COMMANDS:
            return "inference"
    return "read"


class Blocked(RuntimeError):
    """A required safe test fixture or a verified prerequisite is unavailable."""


class CommandFailed(AssertionError):
    pass


def now() -> str:
    return datetime.now(UTC).isoformat()


def require(condition: Any, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    descriptor, temporary = tempfile.mkstemp(prefix=".evidence-", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            json.dump(value, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def dotenv_values(path: Path) -> dict[str, str]:
    result: dict[str, str] = {}
    for raw in path.read_text(encoding="utf-8").splitlines():
        raw = raw.strip()
        if raw.startswith("export "):
            raw = raw[7:]
        if not raw or raw.startswith("#") or "=" not in raw:
            continue
        name, value = raw.split("=", 1)
        if name.strip() not in {
            "GPUSTACK_URL",
            "GPUSTACK_API_KEY",
            "GPUSTACK_ORGANIZATION_ID",
        }:
            continue
        tokens = shlex.split(value, comments=True)
        if len(tokens) != 1 or "$" in tokens[0] or "`" in tokens[0]:
            raise ValueError("Test dotenv must contain literal connection values.")
        result[name.strip()] = tokens[0]
    if not result.get("GPUSTACK_URL") or not result.get("GPUSTACK_API_KEY"):
        raise ValueError("Test dotenv lacks connection values.")
    return result


def command_names(parser: argparse.ArgumentParser) -> list[str]:
    names: list[str] = []

    def visit(current: argparse.ArgumentParser, path: tuple[str, ...]) -> None:
        subcommands = [
            a for a in current._actions if isinstance(a, argparse._SubParsersAction)
        ]
        if current.get_default("handler") is not None:
            names.append(" ".join(path))
        for action in subcommands:
            for name, child in action.choices.items():
                visit(child, (*path, name))

    visit(parser, ())
    return names


class FreshRun:
    def __init__(self, root: Path, directory: Path, cli: Path) -> None:
        self.root, self.directory, self.cli = (
            root.resolve(),
            directory.resolve(),
            cli.absolute(),
        )
        self.directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        if self.directory.is_symlink() or self.directory.stat().st_mode & 0o077:
            raise ValueError("Evidence directory must be private.")
        self.values = dotenv_values(self.root / ".env")
        configured_existing = os.environ.get(
            "GPUSTACK_LIVE_ALLOW_EXISTING_MODEL_IDS", ""
        )
        try:
            self.existing_model_write_ids = {
                int(value.strip())
                for value in configured_existing.split(",")
                if value.strip()
            }
        except ValueError as error:
            raise ValueError(
                "GPUSTACK_LIVE_ALLOW_EXISTING_MODEL_IDS must contain positive integer IDs."
            ) from error
        require(
            all(value > 0 for value in self.existing_model_write_ids),
            "Existing-model write IDs must be positive.",
        )
        self.existing_inference_route_names = {
            value.strip()
            for value in os.environ.get(
                "GPUSTACK_LIVE_ALLOW_EXISTING_ROUTE_NAMES", ""
            ).split(",")
            if value.strip()
        }
        self.secrets = {self.values["GPUSTACK_API_KEY"]}
        self.env = {
            k: v
            for k, v in os.environ.items()
            if not k.startswith(("GPUSTACK_", "RUN_GPUSTACK_", "PYTEST_"))
            and k not in {"PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV"}
        }
        host = urlsplit(self.values["GPUSTACK_URL"]).hostname
        self.env.update(
            self.values,
            HOME=str(self.directory / "home"),
            XDG_CONFIG_HOME=str(self.directory / "config"),
            PYTHONDONTWRITEBYTECODE="1",
            NO_PROXY=f"{host},127.0.0.1,localhost",
        )
        state = self.directory / "run.json"
        if state.exists():
            self.state = json.loads(state.read_text())
            require(
                self.state["cli"] == str(self.cli), "Cannot change the CLI within a run"
            )
            require(
                self.state["server"] == self.values["GPUSTACK_URL"],
                "Cannot change the Server within a run",
            )
        else:
            from gpustack_ctl.cli import build_parser

            self.state = {
                "run_id": uuid4().hex,
                "started_at": now(),
                "server": self.values["GPUSTACK_URL"],
                "cli": str(self.cli),
                "history_reused": False,
                "commands": {
                    name: {"status": "not_run", "cases": []}
                    for name in command_names(build_parser())
                },
                "calls": [],
                "cases": [],
                "owned": {},
                "facts": {},
            }
            self.persist()
        self.active_calls: list[int] | None = None

    @property
    def prefix(self) -> str:
        return "gpustackctl-fresh-" + self.state["run_id"][:12]

    def scrub(self, value: Any) -> Any:
        if isinstance(value, dict):
            return {
                key: (
                    "<redacted>"
                    if key.lower()
                    in {
                        "value",
                        "api_key",
                        "token",
                        "authorization",
                        "password",
                        "secret",
                    }
                    and isinstance(item, str)
                    else self.scrub(item)
                )
                for key, item in value.items()
            }
        if isinstance(value, (list, tuple)):
            return [self.scrub(item) for item in value]
        if isinstance(value, str):
            for secret in self.secrets:
                if secret:
                    value = value.replace(secret, "<redacted>")
        return value

    def persist(self) -> None:
        atomic_json(self.directory / "run.json", self.scrub(self.state))

    def save(self, name: str, value: Any) -> Path:
        path = self.directory / name
        require(not path.exists(), "Evidence paths cannot be overwritten")
        atomic_json(path, self.scrub(value))
        return path

    def private_key(self, name: str, value: str) -> Path:
        self.secrets.add(value)
        path = self.directory / "secrets" / name
        path.parent.mkdir(mode=0o700, exist_ok=True)
        descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(descriptor, "w") as stream:
            stream.write(value)
        return path

    def owned(self, kind: str, label: str) -> dict[str, Any]:
        resource = self.state["owned"].get(kind, {}).get(label)
        if not resource or resource.get("deleted"):
            raise Blocked(f"No live run-owned {kind}/{label} fixture")
        return resource

    def remember(self, kind: str, label: str, resource: dict[str, Any]) -> None:
        identifier = resource.get("id")
        require(
            type(identifier) is int and identifier > 0,
            "Creation did not establish a resource ID",
        )
        baseline = self.state["facts"].get("baseline_ids", {}).get(kind, [])
        require(identifier not in baseline, "Resource existed before this run")
        if kind != "targets":
            require(
                str(resource.get("name", "")).startswith(self.prefix),
                "Creation name is outside this test run",
            )
        self.state["owned"].setdefault(kind, {})[label] = {
            key: resource.get(key)
            for key in ("id", "name", "created_at", "route_id", "model_id")
        }
        self.persist()

    def require_owned_identity(self, identity: dict[str, Any]) -> None:
        for field, kind in (("model_id", "models"), ("route_id", "routes")):
            require(
                identity.get(field)
                in {
                    r["id"]
                    for r in self.state["owned"].get(kind, {}).values()
                    if not r.get("deleted")
                },
                "Plan identity is not a live run-owned resource",
            )

    def read_run_plan(self, path: str) -> dict[str, Any]:
        source = Path(path).resolve()
        require(source.is_relative_to(self.directory), "Plan must belong to this run")
        value = json.loads(source.read_text())
        value = value.get("data", value)
        return value.get("plan", value)

    def mutation_guard(self, args: list[str], effect: str) -> None:
        if effect not in {"write", "inference"}:
            return
        group = args[0]
        require(
            group not in {"workers", "clusters"},
            "Shared infrastructure is not a disposable test fixture",
        )
        if effect == "inference":
            if "--route" in args:
                route = args[args.index("--route") + 1]
                require(
                    route
                    in {
                        r["name"]
                        for r in self.state["owned"].get("routes", {}).values()
                        if not r.get("deleted")
                    }
                    | self.existing_inference_route_names,
                    "Inference must use a run-owned or explicitly allowlisted route",
                )
            elif "--plan-file" in args:
                self.require_owned_identity(
                    self.read_run_plan(args[args.index("--plan-file") + 1])[
                        "target_identity"
                    ]
                )
            else:
                raise AssertionError(
                    "Inference needs a run-owned route or correlated plan"
                )
            return
        if args[:2] in [
            ["routes", "create"],
            ["api-keys", "create"],
            ["access", "create"],
        ]:
            flag = "--key-name" if group == "access" else "--name"
            require(
                flag in args and args[args.index(flag) + 1].startswith(self.prefix),
                "Creation must use this run's unique name",
            )
            return
        if args[:2] == ["models", "file-reset"]:
            require(
                "--id" in args,
                "Model-file reset must name a run-owned file with --id",
            )
            require(
                int(args[args.index("--id") + 1])
                in {
                    r["id"]
                    for r in self.state["owned"].get("model_files", {}).values()
                    if not r.get("deleted")
                },
                "Model file was not created by this run",
            )
            return
        kind = {
            "models": "models",
            "routes": "routes",
            "route-targets": "targets",
            "api-keys": "keys",
            "access": "keys",
        }.get(group)
        if "--id" in args and kind:
            identifier = int(args[args.index("--id") + 1])
            allowed = {
                r["id"]
                for r in self.state["owned"].get(kind, {}).values()
                if not r.get("deleted")
            }
            require(
                identifier in allowed
                or (group == "models" and identifier in self.existing_model_write_ids),
                "Mutation target was not created by this run or explicitly allowlisted",
            )
        elif args[:2] == ["deploy", "apply"]:
            plan = self.read_run_plan(args[args.index("--plan-file") + 1])
            if plan.get("plan_kind") == "deployment":
                require(
                    plan["reviewed_spec"]["name"].startswith(self.prefix),
                    "Deployment plan is outside the test run",
                )
            else:
                identity = plan["target_identity"]
                if identity.get("model_id") not in self.existing_model_write_ids:
                    self.require_owned_identity(identity)
        elif args[:3] == ["models", "rollout", "apply"]:
            record = self.read_run_plan(args[args.index("--rollout-file") + 1])
            self.require_owned_identity(record["spec"]["identity"])
        else:
            raise AssertionError("Unreviewed mutation form in acceptance case")

    def invoke(
        self,
        *arguments: Any,
        effect: str = "read",
        timeout: float = 45,
        stdin_text: str | None = None,
        env: dict[str, str] | None = None,
        plain: bool = False,
        append_globals: bool = True,
    ) -> dict[str, Any]:
        args = list(map(str, arguments))
        inferred = inferred_effect(args)
        require(
            inferred != "write" or effect == "write",
            "Mutation cannot be mislabeled as a read",
        )
        require(
            inferred != "inference" or effect == "inference",
            "Inference cannot be mislabeled as a read",
        )
        if effect == "write":
            require(
                not any(
                    old["argv"] == args
                    and (
                        old["status"] in {"intent", "unknown"}
                        or old.get("request_outcome") == "unknown"
                    )
                    for old in self.state["calls"]
                ),
                "Do not replay an unresolved mutation",
            )
        self.mutation_guard(args, effect)
        number = len(self.state["calls"]) + 1
        require(number <= 300, "Fresh test call bound exceeded")
        record = {
            "id": number,
            "argv": args,
            "effect": effect,
            "started_at": now(),
            "status": "intent",
        }
        self.state["calls"].append(record)
        if self.active_calls is not None:
            self.active_calls.append(number)
        self.persist()
        output_path = self.directory / "calls" / f"{number:03d}.json"
        try:
            invocation = [str(self.cli), *args]
            if append_globals:
                invocation.extend(["--no-input", "--output", "json"])
            result = subprocess.run(
                invocation,
                env=env or self.env,
                cwd=self.directory,
                input=stdin_text,
                capture_output=True,
                text=True,
                timeout=timeout,
            )
            if plain:
                payload = {
                    "ok": result.returncode == 0,
                    "stdout": result.stdout,
                    "stderr": result.stderr,
                }
            else:
                payload = json.loads(result.stdout)
                require(isinstance(payload, dict), "CLI did not return an object")
            if args[:2] in [["access", "create"], ["api-keys", "create"]]:
                data = payload.get("data", {})
                key = data.get("api_key", data.get("resource", {}))
                if isinstance(key, dict) and isinstance(key.get("value"), str):
                    self.secrets.add(key["value"])
            record.update(
                status="returned",
                exit_code=result.returncode,
                ok=payload.get("ok"),
                finished_at=now(),
                file=str(output_path.relative_to(self.directory)),
                request_outcome=(payload.get("data") or {}).get("request_outcome")
                or ((payload.get("errors") or [{}])[0].get("details") or {}).get(
                    "request_outcome"
                ),
            )
            atomic_json(
                output_path,
                self.scrub({**record, "payload": payload, "stderr": result.stderr}),
            )
            self.persist()
            print(
                json.dumps(
                    {
                        "call": number,
                        "command": " ".join(args[:2]),
                        "exit": result.returncode,
                        "ok": payload.get("ok"),
                    }
                ),
                flush=True,
            )
            if result.returncode or payload.get("ok") is not True:
                codes = [e.get("code") for e in payload.get("errors", [])]
                raise CommandFailed(f"CLI failed at call {number}: {codes}")
            return payload
        except CommandFailed:
            raise
        except BaseException as error:
            record.update(
                status="unknown", finished_at=now(), exception=type(error).__name__
            )
            self.persist()
            raise

    def data(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        return self.invoke(*args, **kwargs)["data"]

    def case(
        self,
        command: str,
        scenario: str,
        procedure: Callable[[], Any],
        *,
        scope: str = "live",
        success_status: str = "passed",
    ) -> bool:
        require(command in self.state["commands"], "Case names an absent CLI command")
        entry = {
            "command": command,
            "scenario": scenario,
            "scope": scope,
            "started_at": now(),
            "status": "running",
            "call_ids": [],
            "test_file": str(Path(procedure.__code__.co_filename)),
            "test_sha256": hashlib.sha256(
                Path(procedure.__code__.co_filename).read_bytes()
            ).hexdigest()
            if Path(procedure.__code__.co_filename).is_file()
            else None,
        }
        self.state["cases"].append(entry)
        self.active_calls = entry["call_ids"]
        self.persist()
        try:
            proof = procedure()
            require(
                bool(entry["call_ids"]), "A positive case must execute a fresh CLI call"
            )
            expected = command.split()
            require(
                any(
                    self.state["calls"][i - 1]["argv"][: len(expected)] == expected
                    for i in entry["call_ids"]
                ),
                "Case did not invoke its own command",
            )
            entry.update(status=success_status, proof=proof)
        except Blocked as error:
            entry.update(status="blocked", reason=str(error))
        except Exception as error:
            entry.update(
                status="failed",
                reason=str(error)
                if isinstance(error, AssertionError)
                else type(error).__name__,
            )
        finally:
            self.active_calls = None
            entry["finished_at"] = now()
            row = self.state["commands"][command]
            row["cases"].append(len(self.state["cases"]))
            row["status"] = entry["status"]
            row["scope"] = scope
            self.persist()
            print(
                json.dumps(
                    {
                        "case": command,
                        "status": entry["status"],
                        "reason": entry.get("reason"),
                    }
                ),
                flush=True,
            )
        return entry["status"] == "passed"

    def block(self, command: str, reason: str) -> None:
        def unavailable() -> None:
            raise Blocked(reason)

        self.case(command, "positive execution requires a safe fixture", unavailable)

    def checkpoint_identity(self) -> dict[str, str]:
        return {
            str(p.relative_to(self.root)): hashlib.sha256(p.read_bytes()).hexdigest()
            for folder in ("src", "tests/live")
            for p in sorted((self.root / folder).rglob("*.py"))
        }
