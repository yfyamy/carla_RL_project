"""PPO architecture settings shared by the editor, trainer and viewer."""

import json
from pathlib import Path
import zipfile


ACTIVATIONS = ("Tanh", "ReLU", "LeakyReLU", "ELU", "GELU", "SiLU")
DEFAULT_LAYERS = [{"units": 64, "activation": "Tanh"} for _ in range(2)]
MAX_LAYERS = 12
MAX_UNITS = 2048
OBSERVATION_SIZE = 31
ACTION_SIZE = 2


def validate_layers(layers):
    if not isinstance(layers, list) or len(layers) > MAX_LAYERS:
        raise ValueError(f"Use up to {MAX_LAYERS} hidden layers.")
    validated = []
    for index, layer in enumerate(layers, 1):
        if not isinstance(layer, dict) or set(layer) != {"units", "activation"}:
            raise ValueError(f"Layer {index} needs a neuron count and activation.")
        units, activation = layer["units"], layer["activation"]
        if type(units) is not int or not 1 <= units <= MAX_UNITS:
            raise ValueError(f"Layer {index} needs between 1 and {MAX_UNITS:,} neurons.")
        if activation not in ACTIVATIONS:
            raise ValueError(f"Layer {index} has an unsupported activation.")
        validated.append({"units": units, "activation": activation})
    return validated


def _matches_bound(value, bound, size):
    # SB3 stores NumPy Box bounds as strings in its JSON metadata.
    if not isinstance(value, str) or not value.startswith("[") or not value.endswith("]"):
        return False
    try:
        values = [float(item) for item in value[1:-1].split()]
    except ValueError:
        return False
    return len(values) == size and all(item == bound for item in values)


def checkpoint_metadata(archive, observation_size=OBSERVATION_SIZE):
    data = json.loads(archive.read("data"))
    if not isinstance(data, dict):
        raise ValueError("Checkpoint metadata must be a JSON object.")
    for key, size in (("observation_space", observation_size), ("action_space", ACTION_SIZE)):
        space = data.get(key)
        if (not isinstance(space, dict) or space.get("_shape") != [size]
                or space.get("dtype") != "float32"
                or not _matches_bound(space.get("low"), -1, size)
                or not _matches_bound(space.get("high"), 1, size)):
            raise ValueError("Checkpoint has an incompatible " + key)
    try:
        weights = archive.getinfo("policy.pth")
    except KeyError as error:
        raise ValueError("Checkpoint is missing policy weights.") from error
    if not weights.file_size:
        raise ValueError("Checkpoint is missing policy weights.")
    if data.get("use_sde"):
        raise ValueError("State-dependent exploration checkpoints are unsupported.")
    options = data.get("policy_kwargs") or {}
    policy_class = data.get("policy_class", {})
    if not isinstance(options, dict) or not isinstance(policy_class, dict):
        raise ValueError("Checkpoint policy metadata is invalid.")
    module = policy_class.get("__module__")
    if module == "policy" and set(options) == {"layers"}:
        specification = options["layers"]
    elif module in (None, "stable_baselines3.common.policies") and not options:
        specification = DEFAULT_LAYERS
    else:
        raise ValueError("Choose a standard SB3 PPO checkpoint or one created by this Studio.")
    timesteps = data.get("num_timesteps", 0)
    if type(timesteps) is not int or timesteps < 0:
        raise ValueError("Checkpoint timestep count must be a nonnegative integer.")
    return validate_layers(specification), timesteps


def checkpoint_layers(path, observation_size=OBSERVATION_SIZE):
    with zipfile.ZipFile(path) as archive:
        layers, _ = checkpoint_metadata(archive, observation_size)
    return layers


def training_checkpoint_layers(path, algorithm, observation_size):
    if algorithm == "PPO":
        return checkpoint_layers(path, observation_size)
    path = Path(path)
    record = json.loads(path.with_name("run.json").read_text(encoding="utf-8"))
    if not isinstance(record, dict) or record.get("schema") != 2 or record.get("algorithm") != algorithm:
        raise ValueError(f"Choose a Studio {algorithm} checkpoint with its matching run.json.")
    with zipfile.ZipFile(path) as archive:
        data = json.loads(archive.read("data"))
        space = data.get("observation_space", {})
        if space.get("_shape") != [observation_size]:
            raise ValueError("Checkpoint observations differ from the selected observation source.")
        if archive.getinfo("policy.pth").file_size == 0:
            raise ValueError("Checkpoint is missing policy weights.")
    return validate_layers(record["layers"])
