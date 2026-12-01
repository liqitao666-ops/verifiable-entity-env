"""Small recursive JSON Schema validator for the repository's Draft 2020-12 contracts."""

import json
import math
import re
from pathlib import Path
from typing import Any

from .resources import resolve_resource


def load_schema(name: str) -> dict[str, Any]:
    """Load a checked-in JSON schema by filename."""
    schema_name = Path(name)
    if schema_name.name != name or len(schema_name.parts) != 1:
        raise FileNotFoundError("Unknown schema: " + name)
    path = resolve_resource(Path("schemas") / schema_name)
    if path.parent.name != "schemas" or not path.is_file():
        raise FileNotFoundError("Unknown schema: " + name)
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _matches_type(value: Any, expected: str) -> bool:
    checks = {
        "object": lambda item: isinstance(item, dict),
        "array": lambda item: isinstance(item, list),
        "string": lambda item: isinstance(item, str),
        "boolean": lambda item: isinstance(item, bool),
        "integer": lambda item: isinstance(item, int) and not isinstance(item, bool),
        "number": lambda item: isinstance(item, (int, float)) and not isinstance(item, bool),
        "null": lambda item: item is None,
    }
    return checks.get(expected, lambda item: False)(value)


def validate(instance: Any, schema: dict[str, Any]) -> list[str]:
    """Return every validation error found while walking a schema and value."""
    errors: list[str] = []

    def walk(value: Any, rule: dict[str, Any], path: str) -> None:
        reference = rule.get("$ref")
        if reference:
            if not reference.startswith("#/"):
                errors.append(path + ": only local schema references are supported")
                return
            target: Any = schema
            try:
                for part in reference[2:].split("/"):
                    target = target[part.replace("~1", "/").replace("~0", "~")]
            except (KeyError, TypeError):
                errors.append(path + ": unresolved schema reference " + reference)
                return
            walk(value, target, path)

        for subrule in rule.get("allOf", []):
            walk(value, subrule, path)
        if "anyOf" in rule:
            any_valid = False
            for subrule in rule["anyOf"]:
                checkpoint = len(errors)
                walk(value, subrule, path)
                branch_errors = errors[checkpoint:]
                del errors[checkpoint:]
                if not branch_errors:
                    any_valid = True
                    break
            if not any_valid:
                errors.append(path + ": does not match any allowed schema")
        if "oneOf" in rule:
            successful = 0
            for subrule in rule["oneOf"]:
                checkpoint = len(errors)
                walk(value, subrule, path)
                branch_errors = errors[checkpoint:]
                del errors[checkpoint:]
                successful += not branch_errors
            if successful != 1:
                errors.append(path + ": must match exactly one schema")
        if "not" in rule:
            checkpoint = len(errors)
            walk(value, rule["not"], path)
            branch_errors = errors[checkpoint:]
            del errors[checkpoint:]
            if not branch_errors:
                errors.append(path + ": matches a forbidden schema")

        expected = rule.get("type")
        if expected is not None:
            allowed = expected if isinstance(expected, list) else [expected]
            if not any(_matches_type(value, item) for item in allowed):
                errors.append(path + ": expected type " + " or ".join(allowed))
                return
        if "const" in rule and value != rule["const"]:
            errors.append(path + ": does not equal the required constant")
        if "enum" in rule and value not in rule["enum"]:
            errors.append(path + ": value is outside the permitted enumeration")

        if isinstance(value, dict):
            for required in rule.get("required", []):
                if required not in value:
                    errors.append(path + ": missing required property " + required)
            properties = rule.get("properties", {})
            additional = rule.get("additionalProperties", True)
            for key, item in value.items():
                item_path = path + "." + str(key)
                if key in properties:
                    walk(item, properties[key], item_path)
                elif additional is False:
                    errors.append(item_path + ": additional property is not allowed")
                elif isinstance(additional, dict):
                    walk(item, additional, item_path)
            if "minProperties" in rule and len(value) < rule["minProperties"]:
                errors.append(path + ": has too few properties")
            if "maxProperties" in rule and len(value) > rule["maxProperties"]:
                errors.append(path + ": has too many properties")

        if isinstance(value, list):
            if len(value) < rule.get("minItems", 0):
                errors.append(path + ": has too few items")
            if "maxItems" in rule and len(value) > rule["maxItems"]:
                errors.append(path + ": has too many items")
            if rule.get("uniqueItems") and len(value) != len({json.dumps(item, sort_keys=True) for item in value}):
                errors.append(path + ": items must be unique")
            item_rule = rule.get("items")
            if isinstance(item_rule, dict):
                for index, item in enumerate(value):
                    walk(item, item_rule, path + "[" + str(index) + "]")

        if isinstance(value, str):
            if len(value) < rule.get("minLength", 0):
                errors.append(path + ": string is shorter than minLength")
            if "maxLength" in rule and len(value) > rule["maxLength"]:
                errors.append(path + ": string is longer than maxLength")
            if "pattern" in rule:
                try:
                    matched = re.search(rule["pattern"], value) is not None
                except re.error as exc:
                    errors.append(path + ": invalid schema pattern: " + str(exc))
                    matched = True
                if not matched:
                    errors.append(path + ": string does not match pattern")

        if isinstance(value, (int, float)) and not isinstance(value, bool):
            if not math.isfinite(value):
                errors.append(path + ": number must be finite")
            if "minimum" in rule and value < rule["minimum"]:
                errors.append(path + ": number is below minimum")
            if "maximum" in rule and value > rule["maximum"]:
                errors.append(path + ": number is above maximum")
            if "exclusiveMinimum" in rule and value <= rule["exclusiveMinimum"]:
                errors.append(path + ": number is not above exclusiveMinimum")
            if "exclusiveMaximum" in rule and value >= rule["exclusiveMaximum"]:
                errors.append(path + ": number is not below exclusiveMaximum")

    walk(instance, schema, "$")
    return errors
