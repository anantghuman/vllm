# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The CLI entrypoints of vLLM.

Note that all future modules must be lazily loaded within main
to avoid certain eager import breakage."""

import importlib.metadata
import sys
from argparse import ArgumentError, ArgumentParser
from importlib.util import find_spec

from vllm.logger import configure_logging, configure_logging_from_args, init_logger

logger = init_logger(__name__)


def maybe_run_omni() -> bool:
    # If `--omni` arg is passed to the CLI, delegate to vLLM Omni's entrypoint handling
    if "--omni" not in sys.argv:
        return False

    # NOTE: Check the spec instead of importing directly here, since things could
    # fail with ImportError due to mismatched versions if things are moved around.
    spec = find_spec("vllm_omni")
    if spec is None:
        logger.error(
            "--omni flag requires a valid instance of vllm-omni to be installed."
        )
        sys.exit(1)

    from vllm_omni.entrypoints.cli.main import main as omni_main

    logger.info("Delegating entrypoint handling to vllm-omni")
    omni_main()

    return True


def main():
    if maybe_run_omni():
        return

    import vllm.entrypoints.cli.benchmark.main
    import vllm.entrypoints.cli.collect_env
    import vllm.entrypoints.cli.download_kernels
    import vllm.entrypoints.cli.launch
    import vllm.entrypoints.cli.openai
    import vllm.entrypoints.cli.preload
    import vllm.entrypoints.cli.run_batch
    import vllm.entrypoints.cli.serve
    import vllm.entrypoints.cli.snapshot
    from vllm.entrypoints.common.startup import VLLM_SUBCMD_PARSER_EPILOG, cli_env_setup
    from vllm.utils.argparse_utils import FlexibleArgumentParser

    CMD_MODULES = [
        vllm.entrypoints.cli.openai,
        vllm.entrypoints.cli.serve,
        vllm.entrypoints.cli.launch,
        vllm.entrypoints.cli.benchmark.main,
        vllm.entrypoints.cli.collect_env,
        vllm.entrypoints.cli.download_kernels,
        vllm.entrypoints.cli.preload,
        vllm.entrypoints.cli.run_batch,
        vllm.entrypoints.cli.snapshot,
    ]

    if sys.argv[1:2] != ["snapshot"]:
        cli_env_setup()

    vllm.entrypoints.cli.benchmark.main.maybe_exec_rust_bench()

    # For 'vllm bench *': use CPU instead of UnspecifiedPlatform by default
    if len(sys.argv) > 1 and sys.argv[1] == "bench":
        logger.debug(
            "Bench command detected, must ensure current platform is not "
            "UnspecifiedPlatform to avoid device type inference error"
        )
        from vllm import platforms

        if platforms.current_platform.is_unspecified():
            from vllm.platforms.cpu import CpuPlatform

            platforms.current_platform = CpuPlatform()
            logger.info(
                "Unspecified platform detected, switching to CPU Platform instead."
            )

    parser = FlexibleArgumentParser(
        description="vLLM CLI",
        epilog=VLLM_SUBCMD_PARSER_EPILOG.format(subcmd="[subcommand]"),
    )
    parser.add_argument(
        "-v",
        "--version",
        action="version",
        version=importlib.metadata.version("vllm"),
    )
    subparsers = parser.add_subparsers(required=False, dest="subparser")
    cmds = {}
    for cmd_module in CMD_MODULES:
        if cmd_module is vllm.entrypoints.cli.snapshot:
            new_cmds = cmd_module.cmd_init(
                create_requested=sys.argv[1:3] == ["snapshot", "create"]
            )
        else:
            new_cmds = cmd_module.cmd_init()
        for cmd in new_cmds:
            cmds[cmd.name] = cmd

    selector = ArgumentParser(
        add_help=False, allow_abbrev=parser.allow_abbrev, exit_on_error=False
    )
    selector.add_argument("-h", "--help", action="store_true")
    selector.add_argument("-v", "--version", action="store_true")
    choices = selector.add_subparsers(dest="subparser")
    for name in cmds:
        choices.add_parser(name, add_help=False)
    try:
        selection, _ = selector.parse_known_args(
            ["--help" if arg.startswith("--help=") else arg for arg in sys.argv[1:]]
        )
        selected = None if selection.help or selection.version else selection.subparser
    except ArgumentError:
        selected = None

    for name, cmd in cmds.items():
        if name == selected:
            cmd.subparser_init(subparsers).set_defaults(dispatch_function=cmd.cmd)
        else:
            subparsers.add_parser(name, help=cmd.help, add_help=False)
    args = parser.parse_args()
    if args.subparser in cmds:
        cmd = cmds[args.subparser]
        if hasattr(args, "logging_config") or hasattr(args, "log_level"):
            configure_logging_from_args(args)
        else:
            configure_logging()
        cmd.validate(args)

    if hasattr(args, "dispatch_function"):
        args.dispatch_function(args)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
