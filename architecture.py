"""PPO architecture settings shared by the editor, trainer and viewer."""

import json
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


def checkpoint_metadata(archive):
    data = json.loads(archive.read("data"))
    if not isinstance(data, dict):
        raise ValueError("Checkpoint metadata must be a JSON object.")
    for key, size in (("observation_space", OBSERVATION_SIZE), ("action_space", ACTION_SIZE)):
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


def checkpoint_layers(path):
    with zipfile.ZipFile(path) as archive:
        layers, _ = checkpoint_metadata(archive)
    return layers
