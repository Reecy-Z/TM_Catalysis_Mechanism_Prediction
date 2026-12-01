"""Train AlphaTMC1 on complete TMC-BE or AlphaTMC2 on coordination-masked TMC-BE.

    python AlphaTMC/scripts/train.py --lr 3e-4
    torchrun --standalone --nproc-per-node=3 AlphaTMC/scripts/train.py --alphatmc2

The selected task's JSON supplies training_defaults_override. Explicit CLI
options take precedence. Use --config to supply a file with the same schema.
"""

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from AlphaTMC.model.runtime.trainer import build_parser, main as train


def training_args(argv=None):
    selector = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    selector.add_argument("--alphatmc2", action="store_true")
    selector.add_argument("--task", choices=("complete_tmc_be", "coordination"))
    selector.add_argument("--config", type=Path)
    selected, _ = selector.parse_known_args(argv)
    tasks = {"all_atom_3d": "complete_tmc_be", "coordination_3d": "coordination"}
    requested_task = selected.task
    if selected.alphatmc2:
        if requested_task == "complete_tmc_be":
            selector.error("--alphatmc2 conflicts with --task complete_tmc_be")
        requested_task = "coordination"
    default_config = "coordination_3d" if requested_task == "coordination" else "all_atom_3d"
    config_path = selected.config or ROOT / "configs" / (default_config + ".json")
    try:
        config = json.loads(config_path.read_text())
    except (OSError, ValueError) as error:
        selector.error(str(error))
    if not isinstance(config, dict) or config.get("task", default_config) not in tasks:
        selector.error(f"Unknown model task in {config_path}")
    task = tasks[config.get("task", default_config)]
    if requested_task and requested_task != task:
        selector.error(f"The selected model conflicts with the task in {config_path}")
    parser = build_parser(default_task=task, require_out=False)
    parser.description = __doc__
    parser.formatter_class = argparse.RawDescriptionHelpFormatter
    parser.add_argument(
        "--alphatmc2", action="store_true", help="Train the joint coordination and coordinate model"
    )
    parser.add_argument("--config", type=Path, help="Task JSON with training_defaults_override")
    parser.add_argument(
        "--no-factorized-pair-linear",
        dest="factorized_pair_linear",
        action="store_false",
        default=argparse.SUPPRESS,
        help="Disable the factorized pair projection",
    )
    defaults = config.get("training_defaults_override", {})
    if not isinstance(defaults, dict):
        parser.error("training_defaults_override must be a JSON object")
    options = []
    for name, value in defaults.items():
        flag = "--" + name.replace("_", "-")
        if name in {"task", "alphatmc2", "config", "help"} or flag not in parser._option_string_actions:
            parser.error(f"Unknown training setting {name!r} in {config_path}")
        if isinstance(value, bool):
            if parser._option_string_actions[flag].nargs != 0:
                parser.error(f"{flag} requires a value")
            parser.set_defaults(**{name: value})
        else:
            options.extend([flag, str(value)])
    args = parser.parse_args(options + list(sys.argv[1:] if argv is None else argv))
    if args.out is None:
        model = "AlphaTMC2" if task == "coordination" else "AlphaTMC1"
        args.out = (
            args.resume.resolve().parent if args.resume else ROOT / "AlphaTMC_ckpt" / "training" / model
        )
    return args


if __name__ == "__main__":
    train(args=training_args())
