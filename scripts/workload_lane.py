#!/usr/bin/env python3
"""Shared target-lane and CUDA-selection helpers for workload runners."""

import json
from pathlib import Path

from workload_common import CampaignError


def sm_version(value):
    text = str(value).strip()
    if text.isdigit():
        return int(text)
    parts = text.split(".")
    if len(parts) == 2 and all(part.isdigit() for part in parts):
        return int(parts[0]) * 10 + int(parts[1])
    raise ValueError("expected an integer or major.minor compute capability")


def validate_lane(lane, source):
    """Validate and normalize one target lane loaded from JSON or a campaign."""
    if not isinstance(lane, dict):
        raise CampaignError("%s: lane must be an object" % source)
    if lane.get("schema_version") != 1:
        raise CampaignError("%s: schema_version must be 1" % source)
    if not lane.get("id"):
        raise CampaignError("%s: lane id must be non-empty" % source)

    target = lane.get("target")
    required_target = ("gpu_name", "compute_capability", "sm_count", "device")
    if not isinstance(target, dict):
        raise CampaignError("%s: target must be an object" % source)
    missing_target = [name for name in required_target if name not in target]
    if missing_target:
        raise CampaignError("%s: target omits %s" %
                            (source, ", ".join(missing_target)))
    try:
        target_sm = sm_version(target["compute_capability"])
        target_sms = int(target["sm_count"])
    except (TypeError, ValueError) as problem:
        raise CampaignError("%s: invalid target identity: %s" % (source, problem))

    model_target = lane.get("model_target")
    required_model_target = ("sku", "compute_capability", "sm_count")
    if not isinstance(model_target, dict):
        raise CampaignError("%s: model_target must be an object" % source)
    missing_model_target = [name for name in required_model_target
                            if name not in model_target]
    if missing_model_target:
        raise CampaignError("%s: model_target omits %s" %
                            (source, ", ".join(missing_model_target)))
    try:
        model_sm = sm_version(model_target["compute_capability"])
        model_sms = int(model_target["sm_count"])
    except (TypeError, ValueError) as problem:
        raise CampaignError("%s: invalid model_target identity: %s" %
                            (source, problem))
    if target_sm != model_sm:
        raise CampaignError("%s: target and model_target compute capabilities disagree" % source)
    if target_sms != model_sms:
        raise CampaignError("%s: target and model_target SM counts disagree" % source)

    toolchain = lane.get("toolchain")
    if toolchain is None:
        toolchain = {}
        lane["toolchain"] = toolchain
    if not isinstance(toolchain, dict):
        raise CampaignError("%s: toolchain must be an object" % source)
    default_cuda = toolchain.get("default_cuda_version")
    if default_cuda is not None and (not isinstance(default_cuda, str) or
                                     not default_cuda.strip()):
        raise CampaignError("%s: toolchain.default_cuda_version must be a non-empty string" % source)

    simulation = lane.get("simulation")
    if not isinstance(simulation, dict):
        raise CampaignError("%s: simulation must be an object" % source)
    if simulation.get("reader") != "v2":
        raise CampaignError("%s: simulation.reader must be v2" % source)
    if "full_gpu" in simulation and not isinstance(simulation["full_gpu"], bool):
        raise CampaignError("%s: simulation.full_gpu must be boolean" % source)
    config_files = simulation.get("config_files")
    if not isinstance(config_files, list) or not config_files or \
            any(not isinstance(value, str) or not value for value in config_files):
        raise CampaignError("%s: simulation.config_files must be a non-empty string array" % source)
    simulation = dict(simulation)
    writer_config = simulation.get("trace_writer_config", "config/trace_v2_stage5.txt")
    if not isinstance(writer_config, str) or not writer_config:
        raise CampaignError("%s: simulation.trace_writer_config must be non-empty" % source)
    simulation["trace_writer_config"] = writer_config
    lane["simulation"] = simulation
    return lane


def load_lane(path):
    try:
        with path.open("r", encoding="utf-8") as handle:
            lane = json.load(handle)
    except (OSError, json.JSONDecodeError) as problem:
        raise CampaignError("cannot load lane %s: %s" % (path, problem))
    return validate_lane(lane, str(path))


def legacy_lane(manifest):
    """Compose a lane from an embedded manifest when no lane was given."""
    target = manifest.get("target")
    model_target = manifest.get("model_target")
    if not isinstance(target, dict) or not isinstance(model_target, dict):
        raise CampaignError("manifest has no embedded target; pass --lane")
    if manifest.get("simulation"):
        toolchain = dict(manifest.get("toolchain", {}))
        if toolchain.get("cuda_version"):
            toolchain["default_cuda_version"] = toolchain["cuda_version"]
        elif toolchain.get("cuda"):
            parts = str(toolchain["cuda"]).split(".")
            if len(parts) >= 2:
                toolchain["default_cuda_version"] = ".".join(parts[:2])
        lane = {
            "schema_version": 1,
            "id": manifest.get("lane_id", "embedded-resolved"),
            "target": target,
            "model_target": model_target,
            "toolchain": toolchain,
            "simulation": dict(manifest["simulation"]),
        }
        return validate_lane(lane, "resolved manifest")
    try:
        embedded_sm = sm_version(model_target.get("compute_capability"))
    except (TypeError, ValueError) as problem:
        raise CampaignError("manifest embedded target has invalid compute capability: %s" % problem)
    if embedded_sm != 89:
        raise CampaignError("manifest embedded target is not legacy sm_89; pass --lane")
    return validate_lane({
        "schema_version": 1,
        "id": "embedded-%s-sm%s" %
        (model_target["sku"], model_target["compute_capability"]),
        "target": target,
        "model_target": model_target,
        "toolchain": {"default_cuda_version": None},
        "simulation": {
            "reader": "v2",
            "full_gpu": True,
            "trace_writer_config": "config/trace_v2_stage5.txt",
            "config_files": [
                "config/trace_reader.txt", "config/target_rtx4090.txt",
                "config/memory_structure.txt", "config/memory_latency.txt",
                "config/sm_core.txt", "config/sm_replay.txt",
                "config/tensor_pipe.txt", "config/run_sm89_full_gpu.txt",
            ],
        },
    }, "embedded manifest")


def config_paths(repo_root, lane):
    return [repo_root / Path(name)
            for name in lane["simulation"]["config_files"]]


def resolved_target(lane, hardware):
    """Keep the observed host in the record even for a portable lane."""
    return dict(lane["target"], hostname=hardware["hostname"],
                gpu_name=hardware["gpu"], device=hardware["device"],
                compute_capability=hardware["compute_capability"],
                sm_count=hardware["sm_count"])


def recorded_config_paths(repo_root, paths):
    recorded = []
    for path in paths:
        relative = Path(path)
        if relative.is_absolute():
            try:
                relative = relative.relative_to(repo_root)
            except ValueError:
                relative = Path("config") / relative.name
        recorded.append(str(relative))
    return recorded


def select_cuda_version(lane, requested):
    selected = requested or lane["toolchain"].get("default_cuda_version")
    if not isinstance(selected, str) or not selected.strip():
        raise CampaignError("lane has no CUDA version; pass --cuda-version")
    return selected.strip()


def lane_path(repo_root, lane, key):
    value = lane["simulation"].get(key)
    if not value:
        raise CampaignError("lane simulation omits %s" % key)
    return repo_root / Path(value)


def validate_lane_files(repo_root, lane):
    configs = config_paths(repo_root, lane)
    paths = configs + [lane_path(repo_root, lane, "trace_writer_config")]
    absent = [str(path) for path in paths if not path.is_file()]
    if absent:
        raise CampaignError("lane references absent file(s):\n" + "\n".join(absent))
    values = {}
    for path in configs:
        for raw in path.read_text(encoding="utf-8").splitlines():
            line = raw.split("#", 1)[0].strip()
            if " = " in line:
                key, value = line.split(" = ", 1)
                if key in ("target.sku", "target.compute_capability", "target.sm_count"):
                    values[key] = value.strip()
    required = ("target.sku", "target.compute_capability", "target.sm_count")
    missing = [key for key in required if key not in values]
    if missing:
        raise CampaignError("lane config target omits " + ", ".join(missing))
    expected = lane["model_target"]
    try:
        configured_sm = sm_version(values["target.compute_capability"])
        configured_sms = int(values["target.sm_count"])
    except (TypeError, ValueError) as problem:
        raise CampaignError("lane config target is invalid: %s" % problem)
    if (values["target.sku"] != expected["sku"] or
            configured_sm != sm_version(expected["compute_capability"])):
        raise CampaignError("lane config target disagrees with lane model_target")
    if configured_sms != int(expected["sm_count"]):
        raise CampaignError("lane config target SM count disagrees with lane model_target")
