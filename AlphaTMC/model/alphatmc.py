"""Explicit AlphaTMC versions with strict architecture-aware dispatch."""

import torch
from .joint_model import CoordinationJointEndpoint, CoordinationJointConfig
from .complete_model import AlphaTMC1


class AlphaTMC2(CoordinationJointEndpoint):
    """Original joint architecture and checkpoint keys, unchanged."""

    model_name = "AlphaTMC 2"
    task = "coordination"

    def __init__(self, config=None, vocabulary=None, *, task="coordination"):
        if task != self.task:
            raise ValueError("AlphaTMC 2 uses the coordination task")
        if config is not None and config.stage_c_ligand_metal_film is False:
            raise ValueError("The no-FiLM ablation is supported only for AlphaTMC 1")
        if config is not None and config.coordinate_output != "endpoint":
            raise ValueError("Direct coordinate velocity prediction is supported only for AlphaTMC1")
        super().__init__(config, vocabulary)

    def prepare_input(self, tmc_be, *, identifier="input"):
        from AlphaTMC.model.runtime.alphatmc_inputs import prepare_input

        return prepare_input(
            tmc_be,
            task=self.task,
            vocabulary=self.vocabulary,
            identifier=identifier,
            device=next(self.parameters()).device,
        )


class AlphaTMC:
    """Factory: complete_tmc_be -> AlphaTMC1; coordination -> AlphaTMC2."""

    tasks = ("complete_tmc_be", "coordination")

    def __new__(cls, config=None, vocabulary=None, *, task="complete_tmc_be"):
        if task not in cls.tasks:
            raise ValueError(f"Unknown AlphaTMC task: {task!r}")
        model_cls = AlphaTMC1 if task == "complete_tmc_be" else AlphaTMC2
        return model_cls(config, vocabulary, task=task)

    @classmethod
    def from_checkpoint(cls, path, *, task=None, device="cpu"):
        from AlphaTMC.model.runtime.coordination_discrete_flow import CoordinationVocabulary

        ck = torch.load(path, map_location="cpu", weights_only=False)
        version = ck.get("architecture_version")
        expected = {
            AlphaTMC1.architecture_version: "complete_tmc_be",
            AlphaTMC1.film_architecture_version: "complete_tmc_be",
            AlphaTMC2.architecture_version: "coordination",
        }.get(version)
        if expected is None:
            raise ValueError("Unsupported AlphaTMC checkpoint architecture")
        if task is not None and task != expected:
            raise ValueError(
                "Checkpoint architecture differs from requested AlphaTMC version; no implicit conversion"
            )
        vocabulary = CoordinationVocabulary(tuple(tuple(s) for s in ck["states"]))
        model = cls(cls.checkpoint_config(ck), vocabulary, task=expected)
        if model.architecture_version != version:
            raise ValueError("Checkpoint architecture and FiLM configuration disagree")
        model.load_state_dict(ck["model"], strict=True)
        return model.to(device)

    @staticmethod
    def checkpoint_config(checkpoint):
        config = dict(checkpoint["model_config"])
        # Original AlphaTMC1 checkpoints precede the FiLM config field.
        if checkpoint["architecture_version"] == AlphaTMC1.film_architecture_version:
            config.setdefault("stage_c_ligand_metal_film", True)
        return CoordinationJointConfig(**config)
