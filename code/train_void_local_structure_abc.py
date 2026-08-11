#!/usr/bin/env python3
"""Run the frozen 5,005-update void-local structure A/B/C screen.

This entry point writes one endpoint checkpoint. It contains no evaluator,
packager, promotion path, resume path, or submission integration.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import os
import platform
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import nibabel
import monai
import torch
from monai.losses import SSIMLoss
from torch.utils.data import DataLoader

import coarse_tissue_feedback_contract as F
import coarse_tissue_feedback_loss as L
import models_coarse_tissue_feedback as M
import void_local_structure_deterministic_reflection_pad as P
import void_local_structure_training_contract as C
import void_local_structure_training_data as D


CODE_FILES = (
    "coarse_synthseg_tissue.py",
    "coarse_tissue_feedback_contract.py",
    "coarse_tissue_feedback_loss.py",
    "models_coarse_tissue_feedback.py",
    "models_winner.py",
    "void_local_structure_training_contract.py",
    "void_local_structure_training_data.py",
    "void_local_structure_deterministic_reflection_pad.py",
    "train_void_local_structure_abc.py",
    "winner_repro_data.py",
)


def code_sha256() -> dict[str, str]:
    root = Path(__file__).resolve().parent
    return {name: D.streamed_sha256(root / name) for name in CODE_FILES}


def _clone(value: object) -> object:
    if torch.is_tensor(value):
        return value.detach().cpu().clone()
    if isinstance(value, Mapping):
        return type(value)((key, _clone(item)) for key, item in value.items())
    if isinstance(value, list):
        return [_clone(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_clone(item) for item in value)
    return copy.deepcopy(value)


def _values_equal(first: object, second: object) -> bool:
    if torch.is_tensor(first) and torch.is_tensor(second):
        return (
            first.shape == second.shape
            and first.dtype == second.dtype
            and torch.equal(first.detach().cpu(), second.detach().cpu())
        )
    if isinstance(first, Mapping) and isinstance(second, Mapping):
        return set(first) == set(second) and all(
            _values_equal(first[key], second[key]) for key in first
        )
    if isinstance(first, (list, tuple)) and isinstance(second, (list, tuple)):
        return type(first) is type(second) and len(first) == len(second) and all(
            _values_equal(left, right) for left, right in zip(first, second)
        )
    return type(first) is type(second) and first == second


def load_frozen_source(path: str | Path) -> tuple[dict[str, object], str]:
    leaf = Path(path)
    if leaf.is_symlink() or not leaf.is_file():
        raise FileNotFoundError(f"source checkpoint must be a regular non-symlink file: {leaf}")
    canonical = leaf.resolve(strict=True)
    before = D.streamed_sha256(canonical)
    if before != C.SOURCE_CHECKPOINT_SHA256:
        raise ValueError("source checkpoint SHA256 differs from the frozen epoch-50 source")
    payload = torch.load(canonical, map_location="cpu", weights_only=False)
    after = D.streamed_sha256(canonical)
    if before != after:
        raise RuntimeError("source checkpoint changed while it was loaded")
    if not isinstance(payload, dict):
        raise ValueError("source checkpoint must contain a mapping")
    required = {
        "model",
        "optimizer",
        "epoch",
        "torch_rng_state",
        "cuda_rng_state_all",
        "numpy_rng_state",
        "loader_rng_state",
    }
    if not required <= set(payload):
        raise ValueError(f"source checkpoint lacks fields: {sorted(required - set(payload))}")
    if payload.get("epoch") != C.SOURCE_EPOCH:
        raise ValueError("source checkpoint is not epoch 50")
    if not isinstance(payload.get("model"), Mapping) or not isinstance(
        payload.get("optimizer"), Mapping
    ):
        raise ValueError("source checkpoint lacks model or optimizer state")
    loader_state = payload.get("loader_rng_state")
    if not torch.is_tensor(loader_state) or loader_state.device.type != "cpu":
        raise ValueError("source loader RNG state must be a CPU tensor")
    return payload, str(canonical)


def materialize_schedule(
    loader_rng_state: torch.Tensor, train_case_ids: Sequence[str]
) -> tuple[list[int], list[dict[str, object]], torch.Tensor]:
    if not torch.is_tensor(loader_rng_state) or loader_rng_state.device.type != "cpu":
        raise ValueError("source loader RNG state must be a CPU tensor")
    generator = torch.Generator(device="cpu")
    generator.set_state(loader_rng_state.detach().clone())
    indices = [
        int(index)
        for index in torch.randperm(C.EXPECTED_UPDATES, generator=generator).tolist()
    ]
    records = C.schedule_records(indices, train_case_ids)
    return indices, records, generator.get_state().clone()


def build_base_optimizer_from_source(
    model: M.CoarseTissueFeedbackWinnerUNet,
    source_optimizer_state: Mapping[str, object],
) -> torch.optim.Adam:
    """Restore one source Adam group exactly onto the wrapper's base parameters."""

    optimizer = torch.optim.Adam(
        model.base.parameters(), lr=C.LEARNING_RATE, betas=C.ADAM_BETAS
    )
    source_groups = source_optimizer_state.get("param_groups")
    source_state = source_optimizer_state.get("state")
    target = optimizer.state_dict()
    target_groups = target["param_groups"]
    if not isinstance(source_groups, list) or len(source_groups) != 1:
        raise ValueError("source Adam state must contain exactly one parameter group")
    if not isinstance(source_state, Mapping) or len(target_groups) != 1:
        raise ValueError("source Adam state is malformed")
    source_ids = list(source_groups[0].get("params", []))
    target_ids = list(target_groups[0].get("params", []))
    if len(source_ids) != len(target_ids) or not source_ids:
        raise ValueError("source and wrapper-base optimizer parameter counts differ")
    if set(source_state) != set(source_ids):
        raise ValueError("source Adam state does not cover every base parameter exactly")
    if float(source_groups[0].get("lr")) != C.LEARNING_RATE:
        raise ValueError("source Adam learning rate differs from 1e-4")
    if tuple(source_groups[0].get("betas", ())) != C.ADAM_BETAS:
        raise ValueError("source Adam betas differ from (0.9, 0.999)")
    restored = {
        "state": {
            target_id: _clone(source_state[source_id])
            for source_id, target_id in zip(source_ids, target_ids)
        },
        "param_groups": [
            {
                **{
                    key: _clone(value)
                    for key, value in source_groups[0].items()
                    if key != "params"
                },
                "params": target_ids,
            }
        ],
    }
    optimizer.load_state_dict(restored)
    return optimizer


def build_aux_optimizer(
    model: M.CoarseTissueFeedbackWinnerUNet,
) -> torch.optim.Adam:
    parameters = [
        *model.tissue_head.parameters(),
        *model.tissue_feedback.parameters(),
    ]
    optimizer = torch.optim.Adam(
        parameters, lr=C.LEARNING_RATE, betas=C.ADAM_BETAS
    )
    if optimizer.state:
        raise RuntimeError("fresh auxiliary Adam state is not empty")
    return optimizer


def assert_initial_optimizer_contract(
    models: Mapping[str, M.CoarseTissueFeedbackWinnerUNet],
    base_optimizers: Mapping[str, torch.optim.Adam],
    aux_optimizers: Mapping[str, torch.optim.Adam],
) -> None:
    reference_arm = F.ARMS[0]
    reference_model = models[reference_arm]
    reference_base_optimizer = base_optimizers[reference_arm]
    for arm in F.ARMS:
        model = models[arm]
        if tuple(model.state_dict()) != tuple(reference_model.state_dict()):
            raise RuntimeError(f"initial model state schema differs for {arm}")
        for name, tensor in model.state_dict().items():
            if not torch.equal(tensor, reference_model.state_dict()[name]):
                raise RuntimeError(f"initial model tensor differs for {arm}: {name}")
        for (_, reference_parameter), (name, parameter) in zip(
            reference_model.base.named_parameters(), model.base.named_parameters()
        ):
            if not _values_equal(
                reference_base_optimizer.state[reference_parameter],
                base_optimizers[arm].state[parameter],
            ):
                raise RuntimeError(f"restored base Adam state differs for {arm}: {name}")
        if aux_optimizers[arm].state:
            raise RuntimeError(f"auxiliary Adam state is not dormant before training: {arm}")


def capture_rng() -> dict[str, object]:
    return {
        "cpu": torch.get_rng_state().clone(),
        "cuda": [state.clone() for state in torch.cuda.get_rng_state_all()]
        if torch.cuda.is_available()
        else [],
    }


def restore_rng(snapshot: Mapping[str, object]) -> None:
    torch.set_rng_state(snapshot["cpu"].cpu())
    if torch.cuda.is_available():
        torch.cuda.set_rng_state_all([state.cpu() for state in snapshot["cuda"]])


def same_rng(first: Mapping[str, object], second: Mapping[str, object]) -> bool:
    return _values_equal(first, second)


def image_training_loss(
    prediction: torch.Tensor,
    target: torch.Tensor,
    healthy: torch.Tensor,
    ssim_loss: SSIMLoss,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    selected = healthy > 0
    if not torch.any(selected):
        raise ValueError("training healthy mask is empty")
    mae = torch.abs(prediction[selected] - target[selected]).mean()
    ssim = ssim_loss((prediction + 1.0) * 0.5, (target + 1.0) * 0.5)
    return mae + ssim, mae, ssim


def paired_forward_backward(
    models: Mapping[str, M.CoarseTissueFeedbackWinnerUNet],
    batch: Mapping[str, torch.Tensor],
    ssim_loss: SSIMLoss,
    device: torch.device,
    *,
    use_bf16: bool,
) -> OrderedDict[str, dict[str, object]]:
    """Replay pre-forward RNG for A/B/C and backpropagate each arm once."""

    pre = capture_rng()
    shared_post: dict[str, object] | None = None
    results: OrderedDict[str, dict[str, object]] = OrderedDict()
    model_input = torch.cat((batch["voided"], batch["fill"]), dim=1)
    for arm in F.ARMS:
        restore_rng(pre)
        model = models[arm]
        with torch.autocast(
            device_type=device.type,
            dtype=torch.bfloat16,
            enabled=use_bf16,
        ):
            output = model.forward_arm(model_input, arm)
            prediction = output.image * batch["fill"] + batch["voided"] * (
                1.0 - batch["fill"]
            )
            post = capture_rng()
            image_loss, mae, ssim = image_training_loss(
                prediction, batch["gt"], batch["healthy"], ssim_loss
            )
        if shared_post is None:
            shared_post = post
        elif not same_rng(shared_post, post):
            raise RuntimeError("A/B/C forwards did not consume identical CPU/CUDA RNG")

        spec = F.arm_spec(arm)
        tissue_result = None
        total = image_loss.float()
        if spec.tissue_loss_weight:
            with torch.autocast(device_type=device.type, enabled=False):
                tissue_result = L.healthy_void_tissue_loss(
                    output.tissue_logits.float(),
                    batch["tissue"],
                    batch["healthy"],
                    quartile_indices=batch["quartile_index"],
                )
                total = total + C.TISSUE_LOSS_WEIGHT * tissue_result.loss
        if not torch.isfinite(total):
            raise FloatingPointError(f"non-finite total loss for {arm}")
        total.backward()
        if not same_rng(capture_rng(), post):
            raise RuntimeError(f"backward unexpectedly changed CPU/CUDA RNG for {arm}")
        results[arm] = {
            "prediction": prediction.detach(),
            "total_loss": total.detach(),
            "image_loss": image_loss.detach(),
            "mae": mae.detach(),
            "ssim_loss": ssim.detach(),
            "tissue_loss": None if tissue_result is None else tissue_result.loss.detach(),
            "tissue_dice": None
            if tissue_result is None
            else tissue_result.macro_dice.detach(),
        }
    if shared_post is None:
        raise RuntimeError("paired forward did not execute any arms")
    restore_rng(shared_post)
    return results


@torch.no_grad()
def replay_source_base_prediction(
    model: M.CoarseTissueFeedbackWinnerUNet,
    batch: Mapping[str, torch.Tensor],
    device: torch.device,
    *,
    use_bf16: bool,
) -> tuple[torch.Tensor, dict[str, object]]:
    """Replay the loaded Winner base once without advancing process RNG."""

    pre = capture_rng()
    model_input = torch.cat((batch["voided"], batch["fill"]), dim=1)
    try:
        with torch.autocast(
            device_type=device.type,
            dtype=torch.bfloat16,
            enabled=use_bf16,
        ):
            base_output = model.base(model_input)
            prediction = base_output * batch["fill"] + batch["voided"] * (
                1.0 - batch["fill"]
            )
        post = capture_rng()
    finally:
        restore_rng(pre)
    return prediction.detach(), post


def assert_first_step_result_contract(
    results: Mapping[str, Mapping[str, object]],
) -> None:
    """Require the zero-start A/B/C forward and loss equalities bitwise."""

    reference = results[F.IMAGE_ONLY_ARM]
    for arm in F.ARMS[1:]:
        candidate = results[arm]
        for key in ("prediction", "image_loss", "mae", "ssim_loss"):
            if not torch.equal(candidate[key], reference[key]):
                raise RuntimeError(f"first-step A/B/C {key} differs for {arm}")
    auxiliary = results[F.AUX_ONLY_ARM]
    feedback = results[F.AUX_FEEDBACK_ARM]
    for key in ("tissue_loss", "tissue_dice", "total_loss"):
        if not torch.equal(auxiliary[key], feedback[key]):
            raise RuntimeError(f"first-step B/C {key} differs")


def _nonzero_gradient(parameter: torch.nn.Parameter) -> bool:
    return parameter.grad is not None and bool(torch.count_nonzero(parameter.grad).item())


def assert_first_step_gradient_contract(
    models: Mapping[str, M.CoarseTissueFeedbackWinnerUNet],
) -> None:
    image_only = models[F.IMAGE_ONLY_ARM]
    aux_only = models[F.AUX_ONLY_ARM]
    feedback = models[F.AUX_FEEDBACK_ARM]
    if any(parameter.grad is not None for parameter in image_only.tissue_head.parameters()):
        raise RuntimeError("arm A unexpectedly produced tissue-head gradients")
    if image_only.tissue_feedback.weight.grad is not None:
        raise RuntimeError("arm A unexpectedly produced feedback gradients")
    if not all(_nonzero_gradient(parameter) for parameter in aux_only.tissue_head.parameters()):
        raise RuntimeError("arm B did not produce all tissue-head gradients")
    if aux_only.tissue_feedback.weight.grad is not None:
        raise RuntimeError("arm B unexpectedly produced feedback gradients")
    if not _nonzero_gradient(feedback.tissue_feedback.weight):
        raise RuntimeError("only arm C must have a nonzero feedback gradient")

    for (name_b, parameter_b), (name_c, parameter_c) in zip(
        aux_only.base.named_parameters(), feedback.base.named_parameters()
    ):
        if name_b != name_c or parameter_b.grad is None or parameter_c.grad is None:
            raise RuntimeError("B/C base gradient schemas differ")
        if not torch.equal(parameter_b.grad, parameter_c.grad):
            raise RuntimeError(f"first-step B/C base gradients differ: {name_b}")
    for (name_b, parameter_b), (name_c, parameter_c) in zip(
        aux_only.tissue_head.named_parameters(), feedback.tissue_head.named_parameters()
    ):
        if name_b != name_c or parameter_b.grad is None or parameter_c.grad is None:
            raise RuntimeError("B/C tissue-head gradient schemas differ")
        if not torch.equal(parameter_b.grad, parameter_c.grad):
            raise RuntimeError(f"first-step B/C tissue-head gradients differ: {name_b}")


class ScalarSummary:
    def __init__(self) -> None:
        self.count = 0
        self.total = 0.0
        self.minimum = float("inf")
        self.maximum = -float("inf")

    def add(self, value: float) -> None:
        observed = float(value)
        if not np.isfinite(observed):
            raise FloatingPointError("training summary received a non-finite value")
        self.count += 1
        self.total += observed
        self.minimum = min(self.minimum, observed)
        self.maximum = max(self.maximum, observed)

    def record(self) -> dict[str, float | int]:
        if not self.count:
            return {"count": 0, "mean": 0.0, "min": 0.0, "max": 0.0}
        return {
            "count": self.count,
            "mean": self.total / self.count,
            "min": self.minimum,
            "max": self.maximum,
        }


def configure_numeric_runtime(cuda_index: int) -> tuple[torch.device, dict[str, object]]:
    if os.environ.get("CUBLAS_WORKSPACE_CONFIG") != C.CUBLAS_WORKSPACE_CONFIG:
        raise RuntimeError(
            f"CUBLAS_WORKSPACE_CONFIG must be {C.CUBLAS_WORKSPACE_CONFIG!r}"
        )
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("the screen requires exactly one visible CUDA device")
    device = torch.device(f"cuda:{cuda_index}")
    torch.cuda.set_device(device)
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("the selected GPU does not support BF16")
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    runtime = {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "monai": monai.__version__,
        "numpy": np.__version__,
        "nibabel": nibabel.__version__,
        "gpu_name": torch.cuda.get_device_name(device),
        "gpu_capability": list(torch.cuda.get_device_capability(device)),
    }
    if runtime != C.EXPECTED_RUNTIME:
        raise RuntimeError(f"runtime differs from the frozen CHPC H100 NVL target: {runtime}")
    observed = {
        "one_process_one_gpu": True,
        "parameter_dtype": "float32",
        "autocast": "bfloat16",
        "grad_scaler": False,
        "deterministic_algorithms": True,
        "cudnn_benchmark": False,
        "tf32": True,
        "paired_cpu_cuda_rng_replay": True,
        "post_forward_rng_equality_required": True,
        "deterministic_reflection_padding": "fixed_order_separable_slice_add_v1",
        "reflection_pad_replacements_per_arm": 14,
        "base_gradient_clip_norm": C.GRADIENT_CLIP_NORM,
        "aux_gradient_clip_norm": C.GRADIENT_CLIP_NORM,
        "automatic_promotion": False,
        "submission_authorized": False,
        "official_evaluation": False,
        "runtime": runtime,
    }
    if observed != C.EXECUTION_CONTRACT:
        raise RuntimeError("numeric execution contract differs from the frozen contract")
    return device, observed


def _batch_to_device(batch: Mapping[str, object], device: torch.device) -> dict[str, object]:
    moved: dict[str, object] = {}
    for key, value in batch.items():
        if torch.is_tensor(value):
            moved[key] = value.to(device, non_blocking=True)
        else:
            moved[key] = value
    return moved


def _atomic_save(path: Path, payload: Mapping[str, object]) -> None:
    if path.exists() or path.is_symlink():
        raise FileExistsError(f"refusing to overwrite the fixed endpoint: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with temporary.open("xb") as handle:
            torch.save(dict(payload), handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.link(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def run(args: argparse.Namespace) -> dict[str, object]:
    endpoint_path = Path(args.out)
    if endpoint_path.exists() or endpoint_path.is_symlink():
        raise FileExistsError(f"fixed endpoint already exists: {endpoint_path}")
    source, source_path = load_frozen_source(args.source_checkpoint)
    split = D.reconstruct_exact_split(args.data)
    mask_binding = D.validate_fold_clean_mask_bundle(
        args.masks,
        args.mask_manifest,
        split["train_case_ids"],
        split["validation_case_ids"],
    )
    synthseg_manifest = D.build_synthseg_manifest(split["all"], args.structures)
    synthseg_audit = D.validate_synthseg_audit(
        args.synthseg_audit,
        args.expected_synthseg_audit_sha256,
        args.data,
        args.structures,
        synthseg_manifest,
    )
    training_input_manifest = D.build_training_input_manifest(
        split["training"], synthseg_audit["audit"]
    )
    quartile_records = D.freeze_training_quartiles(
        split["train_case_ids"], mask_binding["root"]
    )
    quartile_sha256 = C.canonical_sha256(quartile_records)
    if quartile_sha256 != C.EXPECTED_QUARTILES_SEMANTIC_SHA256:
        raise RuntimeError("training quartiles differ from the frozen mask-bundle assignment")
    schedule_indices, schedule, schedule_final_state = materialize_schedule(
        source["loader_rng_state"], split["train_case_ids"]
    )
    schedule_sha256 = C.canonical_sha256(schedule)
    if schedule_sha256 != C.EXPECTED_SCHEDULE_SEMANTIC_SHA256:
        raise RuntimeError("training schedule differs from the frozen source-derived order")
    if C.canonical_sha256(split["train_case_ids"]) != C.EXPECTED_TRAIN_CASE_IDS_SEMANTIC_SHA256:
        raise RuntimeError("training cases differ from the frozen split")
    if C.canonical_sha256(split["validation_case_ids"]) != (
        C.EXPECTED_VALIDATION_CASE_IDS_SEMANTIC_SHA256
    ):
        raise RuntimeError("validation cases differ from the frozen split")
    schedule_final_sha256 = hashlib.sha256(
        schedule_final_state.contiguous().numpy().tobytes(order="C")
    ).hexdigest()
    if schedule_final_sha256 != C.EXPECTED_SCHEDULE_GENERATOR_FINAL_STATE_SHA256:
        raise RuntimeError("schedule generator final state differs from the frozen source")
    initial_code_sha256 = code_sha256()

    device, numeric_contract = configure_numeric_runtime(args.cuda_index)
    dataset = D.VoidLocalStructureDataset(
        split["training"], mask_binding["root"], args.structures, quartile_records
    )
    worker_generator = torch.Generator(device="cpu").manual_seed(C.WORKER_SEED)
    worker_initial_state = worker_generator.get_state().clone()
    loader = DataLoader(
        dataset,
        batch_size=1,
        sampler=D.FixedScheduleSampler(schedule_indices),
        num_workers=args.workers,
        pin_memory=True,
        persistent_workers=args.workers > 0,
        generator=worker_generator,
        drop_last=False,
    )

    models = M.build_arm_models_from_winner_state_dict(source["model"])
    for arm, model in models.items():
        replacements = P.install_void_local_structure_deterministic_padding(model)
        if replacements != 14:
            raise RuntimeError(f"Winner reflection-pad schema changed for {arm}: {replacements}")
        model.to(device).float().train()
    base_optimizers = OrderedDict(
        (
            arm,
            build_base_optimizer_from_source(model, source["optimizer"]),
        )
        for arm, model in models.items()
    )
    aux_optimizers = OrderedDict(
        (arm, build_aux_optimizer(model)) for arm, model in models.items()
    )
    assert_initial_optimizer_contract(models, base_optimizers, aux_optimizers)
    ssim_loss = SSIMLoss(spatial_dims=3, data_range=1.0).to(device)

    torch.set_rng_state(source["torch_rng_state"].cpu())
    cuda_states = source["cuda_rng_state_all"]
    if not isinstance(cuda_states, list) or not cuda_states:
        raise ValueError("source checkpoint has no CUDA RNG continuation state")
    torch.cuda.set_rng_state(cuda_states[0].cpu(), device=device)
    np.random.set_state(source["numpy_rng_state"])

    metric_names = (
        "total_loss",
        "image_loss",
        "mae",
        "ssim_loss",
        "tissue_loss",
        "tissue_dice",
        "base_gradient_norm_before_clip",
        "aux_gradient_norm_before_clip",
    )
    summaries = {
        arm: {name: ScalarSummary() for name in metric_names} for arm in F.ARMS
    }
    observed_schedule: list[dict[str, object]] = []
    first_step_contract_passed = False
    for position, raw_batch in enumerate(loader):
        expected = schedule[position]
        observed = {
            "position": position,
            "dataset_index": int(raw_batch["dataset_index"][0]),
            "case_id": str(raw_batch["case_id"][0]),
            "mask_index": int(raw_batch["mask_index"][0]),
        }
        if observed != expected:
            raise RuntimeError(f"DataLoader deviated from the frozen schedule at {position}")
        observed_schedule.append(observed)
        batch = _batch_to_device(raw_batch, device)
        source_prediction = None
        source_post_rng = None
        if position == 0:
            source_prediction, source_post_rng = replay_source_base_prediction(
                models[F.IMAGE_ONLY_ARM], batch, device, use_bf16=True
            )
        for arm in F.ARMS:
            base_optimizers[arm].zero_grad(set_to_none=True)
            aux_optimizers[arm].zero_grad(set_to_none=True)
        step = paired_forward_backward(
            models, batch, ssim_loss, device, use_bf16=True
        )
        if position == 0:
            assert_first_step_result_contract(step)
            if not torch.equal(source_prediction, step[F.IMAGE_ONLY_ARM]["prediction"]):
                raise RuntimeError("first-step arm A differs from the loaded Winner base")
            if not same_rng(capture_rng(), source_post_rng):
                raise RuntimeError("first-step source/A dropout RNG consumption differs")
            assert_first_step_gradient_contract(models)
            first_step_contract_passed = True

        for arm in F.ARMS:
            model = models[arm]
            base_norm = torch.nn.utils.clip_grad_norm_(
                model.base.parameters(), C.GRADIENT_CLIP_NORM
            )
            aux_norm = torch.nn.utils.clip_grad_norm_(
                [*model.tissue_head.parameters(), *model.tissue_feedback.parameters()],
                C.GRADIENT_CLIP_NORM,
            )
            if not torch.isfinite(base_norm) or not torch.isfinite(aux_norm):
                raise FloatingPointError(f"non-finite gradient norm for {arm} at {position}")
            base_optimizers[arm].step()
            if arm != F.IMAGE_ONLY_ARM:
                aux_optimizers[arm].step()
            values = {
                **step[arm],
                "base_gradient_norm_before_clip": base_norm,
                "aux_gradient_norm_before_clip": aux_norm,
            }
            for name in metric_names:
                value = values[name]
                if value is not None:
                    summaries[arm][name].add(float(value))
        if position % 100 == 0 or position + 1 == C.EXPECTED_UPDATES:
            print(
                f"[pair {position + 1:04d}/{C.EXPECTED_UPDATES}] "
                f"A={float(step[F.IMAGE_ONLY_ARM]['total_loss']):.5f} "
                f"B={float(step[F.AUX_ONLY_ARM]['total_loss']):.5f} "
                f"C={float(step[F.AUX_FEEDBACK_ARM]['total_loss']):.5f}",
                flush=True,
            )

    if len(observed_schedule) != C.EXPECTED_UPDATES or observed_schedule != schedule:
        raise RuntimeError("training did not consume the exact one-pass 5,005-update schedule")
    if not first_step_contract_passed:
        raise RuntimeError("first-step B/C gradient contract was not exercised")
    if aux_optimizers[F.IMAGE_ONLY_ARM].state:
        raise RuntimeError("arm A auxiliary optimizer did not remain dormant")
    feedback_parameter_b = models[F.AUX_ONLY_ARM].tissue_feedback.weight
    if feedback_parameter_b in aux_optimizers[F.AUX_ONLY_ARM].state:
        raise RuntimeError("arm B feedback Adam state did not remain dormant")

    if D.streamed_sha256(source_path) != C.SOURCE_CHECKPOINT_SHA256:
        raise RuntimeError("source checkpoint changed during training")
    if D.streamed_sha256(mask_binding["manifest_path"]) != mask_binding["manifest_sha256"]:
        raise RuntimeError("fold-clean mask manifest changed during training")
    for archive in mask_binding["archives"]:
        if D.streamed_sha256(archive["path"]) != archive["sha256"]:
            raise RuntimeError(f"mask archive changed during training: {archive['case_id']}")
    for record in synthseg_manifest:
        if D.streamed_sha256(record["path"]) != record["sha256"]:
            raise RuntimeError(f"SynthSeg file changed during training: {record['case_id']}")
    for record in training_input_manifest:
        if D.streamed_sha256(record["t1n_path"]) != record["t1n_sha256"]:
            raise RuntimeError(f"training T1 changed during training: {record['case_id']}")
        if D.streamed_sha256(record["mask_unhealthy_path"]) != record[
            "mask_unhealthy_sha256"
        ]:
            raise RuntimeError(
                f"training unhealthy mask changed during training: {record['case_id']}"
            )
    if D.streamed_sha256(synthseg_audit["path"]) != synthseg_audit["file_sha256"]:
        raise RuntimeError("frozen SynthSeg corpus audit changed during training")
    if code_sha256() != initial_code_sha256:
        raise RuntimeError("void-local structure training code changed during training")

    final_rng = capture_rng()
    endpoint = {
        "schema": C.SCHEMA,
        "status": C.STATUS,
        "source_checkpoint_sha256": C.SOURCE_CHECKPOINT_SHA256,
        "split": {
            "fold": C.FOLD,
            "folds": C.FOLDS,
            "split_seed": C.SPLIT_SEED,
            "train_count": C.EXPECTED_TRAIN_CASES,
            "validation_count": C.EXPECTED_VALIDATION_CASES,
            "train_case_ids": list(split["train_case_ids"]),
            "validation_case_ids": list(split["validation_case_ids"]),
            "no_patient_overlap": True,
        },
        "schedule": {
            "construction": "source_checkpoint.loader_rng_state_then_torch.randperm_5005",
            "records": schedule,
            "semantic_sha256": schedule_sha256,
            "observed_semantic_sha256": C.canonical_sha256(observed_schedule),
        },
        "quartiles": {
            "construction": "sort_healthy_voxels_case_id_mask_index_then_numpy_array_split_4",
            "records": quartile_records,
            "counts": {"Q1": 1252, "Q2": 1251, "Q3": 1251, "Q4": 1251},
            "semantic_sha256": quartile_sha256,
        },
        "execution": numeric_contract,
        "optimizer_updates": C.EXPECTED_UPDATES,
        "arms": OrderedDict(
            (
                arm,
                {
                    "model": _clone(models[arm].state_dict()),
                    "base_optimizer": _clone(base_optimizers[arm].state_dict()),
                    "aux_optimizer": _clone(aux_optimizers[arm].state_dict()),
                    "training_totals": {
                        name: summary.record() for name, summary in summaries[arm].items()
                    },
                },
            )
            for arm in F.ARMS
        ),
        "rng": {
            "final_cpu": _clone(final_rng["cpu"]),
            "final_cuda_all": _clone(final_rng["cuda"]),
            "final_numpy": _clone(np.random.get_state()),
            "worker_initial": _clone(worker_initial_state),
            "worker_final": _clone(worker_generator.get_state()),
            "schedule_generator_final": _clone(schedule_final_state),
        },
        "provenance": {
            "source_checkpoint_path": source_path,
            "mask_root": mask_binding["root"],
            "mask_manifest_path": mask_binding["manifest_path"],
            "mask_manifest_sha256": mask_binding["manifest_sha256"],
            "synthseg_root": str(Path(args.structures).resolve(strict=True)),
            "synthseg_manifest": synthseg_manifest,
            "synthseg_manifest_semantic_sha256": C.canonical_sha256(synthseg_manifest),
            "synthseg_audit_path": synthseg_audit["path"],
            "synthseg_audit_sha256": synthseg_audit["file_sha256"],
            "synthseg_audit_semantic_sha256": synthseg_audit["semantic_sha256"],
            "training_input_manifest": training_input_manifest,
            "training_input_manifest_semantic_sha256": C.canonical_sha256(
                training_input_manifest
            ),
            "code_sha256": initial_code_sha256,
        },
    }
    C.validate_endpoint_schema(endpoint)
    _atomic_save(endpoint_path, endpoint)
    return {
        "endpoint": str(endpoint_path.resolve(strict=True)),
        "sha256": D.streamed_sha256(endpoint_path),
        "optimizer_updates": C.EXPECTED_UPDATES,
        "status": C.STATUS,
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True)
    parser.add_argument("--masks", required=True)
    parser.add_argument("--mask-manifest", required=True)
    parser.add_argument("--structures", required=True)
    parser.add_argument("--synthseg-audit", required=True)
    parser.add_argument("--expected-synthseg-audit-sha256", required=True)
    parser.add_argument("--source-checkpoint", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--cuda-index", type=int, default=0)
    args = parser.parse_args(argv)
    if args.workers < 0:
        parser.error("--workers must be non-negative")
    if args.cuda_index != 0:
        parser.error("exactly one visible GPU is required, so --cuda-index must be 0")
    return args


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    result = run(args)
    print(C.canonical_json_bytes(result).decode("ascii"), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
