"""Compare EXL3 plans and compiled manifests without importing the CUDA exporter."""
import json


def metadata_diff(predicted: dict, compiled: dict) -> dict:
    """Compare every predicted field with the raw v41_exl3.json from Stage B."""
    actual = dict(compiled)

    # Only object ABIs, wrappers and artifact digests require code generation.
    def object_metadata(obj):
        post_compile = {"wrapper", "parameters", "object_sha256", "header_sha256",
                        "pointer_slots", "scalar_slots", "pointer_bindings"}
        return {key: value for key, value in obj.items() if key not in post_compile}

    actual["objects"] = [object_metadata(obj) for obj in compiled["objects"]]
    for name in ("header_sum", "header_core"):
        if name in compiled:
            actual[name] = object_metadata(compiled[name])
    if "route_preparation" in compiled:
        route = dict(compiled["route_preparation"])
        del route["sha256"]
        actual["route_preparation"] = route

    def canonical(value):
        return json.dumps(value, sort_keys=True, allow_nan=False)

    return {key: {"predicted": predicted.get(key), "compiled": actual.get(key)}
            for key in sorted(predicted.keys() | actual.keys())
            if key not in predicted or key not in actual or canonical(predicted[key]) != canonical(actual[key])}


def verify_metadata(predicted: dict, compiled: dict) -> None:
    if diff := metadata_diff(predicted, compiled):
        raise ValueError(f"EXL3 metadata mismatch: {json.dumps(diff, sort_keys=True)}")
