# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Exercise command selection in fresh processes, before imports are cached."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest


def _run_cli(*args: str, env: dict[str, str] | None = None):
    script = """
import json
import sys

sys.argv[0] = "vllm"
try:
    from vllm.entrypoints.cli.main import main
    main()
finally:
    imports = sorted(name for name in sys.modules if name.startswith("vllm."))
    print("CLI_IMPORTS=" + json.dumps(imports), file=sys.stderr)
"""
    result = subprocess.run(
        [sys.executable, "-c", script, *args],
        env=os.environ
        | {
            "VLLM_PLUGINS": "",
            "VLLM_USE_RUST_BENCH": "0",
            "VLLM_LOGGING_LEVEL": "ERROR",
            "COLUMNS": "80",
        }
        | (env or {}),
        capture_output=True,
        text=True,
        timeout=90,
    )
    imports = next(
        (
            line.removeprefix("CLI_IMPORTS=")
            for line in result.stderr.splitlines()
            if line.startswith("CLI_IMPORTS=")
        ),
        "[]",
    )
    result.stderr = "\n".join(
        line
        for line in result.stderr.splitlines()
        if not line.startswith("CLI_IMPORTS=")
    )
    return result, json.loads(imports)


@pytest.mark.parametrize(
    "args",
    [
        (),
        ("--help",),
        ("--version",),
        ("--version", "serve"),
        ("--help=all", "serve"),
        ("chat", "--help"),
        ("complete", "--help"),
        ("snapshot", "inspect", "--help"),
    ],
)
def test_cli_help_does_not_initialize_unselected_commands(args):
    result, imports = _run_cli(*args)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip()
    assert "vllm.engine.arg_utils" not in imports
    assert "vllm.entrypoints.common.cli_args" not in imports
    assert "vllm.entrypoints.launchers.api_server.entry" not in imports


def test_top_level_help_preserves_commands_and_descriptions():
    result, _ = _run_cli("--help")
    assert result.returncode == 0, result.stderr
    assert (
        "{chat,complete,serve,launch,bench,collect-env,download-kernels,"
        "preload,run-batch,snapshot}"
    ) in result.stdout
    assert "Start collecting environment information." in result.stdout
    assert "Launch individual vLLM components." in result.stdout


@pytest.mark.parametrize(
    "args, error",
    [
        (("unknown-command",), "invalid choice: 'unknown-command'"),
        (("chat", "--unknown-option"), "unrecognized arguments: --unknown-option"),
        (("serve", "--task", "embed"), "Hint: --task is not a vllm serve option"),
    ],
)
def test_cli_argument_errors_preserved(args, error):
    result, _ = _run_cli(*args)
    assert result.returncode == 2, result.stderr
    assert error in result.stderr


@pytest.mark.parametrize(
    "command, prog",
    [
        (("serve",), "vllm serve"),
        (("launch", "render"), "vllm launch <component> [options] render"),
        (("run-batch",), "vllm run-batch"),
    ],
)
def test_selected_command_keeps_plugin_arguments(tmp_path: Path, command, prog):
    metadata = tmp_path / "cli_test-0.0.0.dist-info"
    metadata.mkdir()
    (metadata / "METADATA").write_text("Name: cli-test\nVersion: 0.0.0\n")
    (metadata / "entry_points.txt").write_text(
        "[vllm.platform_plugins]\ncli_test = cli_test:platform_plugin\n"
        "[vllm.general_plugins]\ncli_test = cli_test:general_plugin\n"
    )
    events = tmp_path / "events.jsonl"
    (tmp_path / "cli_test.py").write_text("""
import json
import os
from vllm.platforms.cpu import CpuPlatform

def record(event):
    with open(os.environ["CLI_TEST_EVENTS"], "a") as f:
        f.write(json.dumps(event) + "\\n")

def platform_plugin():
    return "cli_test.TestPlatform"

def general_plugin():
    record({"general": os.environ.get("VLLM_WORKER_MULTIPROC_METHOD")})

class TestPlatform(CpuPlatform):
    @classmethod
    def pre_register_and_update(cls, parser=None):
        if parser is not None:
            record({"parser": parser.prog})
            parser.add_argument("--test-cli-value", type=int)
""")
    env = {
        "PYTHONPATH": os.pathsep.join([str(tmp_path), os.getenv("PYTHONPATH", "")]),
        "VLLM_PLUGINS": "cli_test",
        "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
        "CLI_TEST_EVENTS": str(events),
    }
    result, _ = _run_cli(*command, "--test-cli-value", "7", "--help", env=env)
    assert result.returncode == 0, result.stderr
    recorded = [json.loads(line) for line in events.read_text().splitlines()]
    assert recorded == [{"general": "spawn"}, {"parser": prog}]

    result, _ = _run_cli(*command, "--test-cli-value", "invalid", env=env)
    assert result.returncode == 2, result.stderr
    assert "invalid int value: 'invalid'" in result.stderr


def test_rust_benchmark_delegation_precedes_parser_construction(tmp_path: Path):
    binary = tmp_path / "vllm-rs"
    binary.write_text(
        f"#!{sys.executable}\n"
        "import json, os, sys\n"
        'method = os.environ["VLLM_WORKER_MULTIPROC_METHOD"]\n'
        "print(json.dumps([sys.argv[1:], method]))\n"
    )
    binary.chmod(0o755)
    result, _ = _run_cli(
        "bench",
        "serve",
        "--help",
        env={
            "VLLM_USE_RUST_BENCH": "1",
            "VLLM_RUST_FRONTEND_PATH": str(binary),
            "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
        },
    )
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout) == [["bench", "serve", "--help"], "spawn"]
