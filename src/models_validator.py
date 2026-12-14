"""Pydantic models used to validate the inputs and the final results."""

from enum import Enum
from typing import Any

from pydantic import BaseModel, ConfigDict, field_validator


class ValidationInputError(Exception):
    """Error raised when an input file is missing or invalid."""


class Type(Enum):
    """The parameter types that the decoder knows how to generate."""

    NUMBER = "number"
    INTEGER = "integer"
    STRING = "string"
    BOOLEAN = "boolean"
    UNKNOWN = "unknown"


class PromptTest(BaseModel):
    """One natural-language request to translate."""

    model_config = ConfigDict(extra="forbid")

    prompt: str

    @field_validator("prompt")
    @classmethod
    def not_empty(cls, value: str) -> str:
        """Reject empty prompts.

        Args:
            value (str): the prompt text.
        """
        if not value.strip():
            raise ValueError("empty prompt")
        return value


class ParameterSpec(BaseModel):
    """The description of one function parameter."""

    model_config = ConfigDict(extra="ignore")

    type: str

    @field_validator("type")
    @classmethod
    def known_type(cls, value: str) -> str:
        """Reject any type the decoder cannot generate.

        Args:
            value (str): the type written in the definitions file.
        """
        allowed = [t.value for t in Type if t != Type.UNKNOWN]
        if value not in allowed:
            raise ValueError(f"unknown type {value!r}, expected one of "
                             f"{', '.join(allowed)}")
        return value

    @property
    def kind(self) -> Type:
        """Return the known type, or UNKNOWN for anything unsupported."""
        try:
            return Type(self.type)
        except ValueError:
            return Type.UNKNOWN


class ReturnSpec(BaseModel):
    """The description of what a function returns."""

    model_config = ConfigDict(extra="ignore")

    type: str = "string"


class FunctionDef(BaseModel):
    """One function the model is allowed to call."""

    model_config = ConfigDict(extra="ignore")

    name: str
    description: str
    parameters: dict[str, ParameterSpec]
    returns: ReturnSpec = ReturnSpec()

    @field_validator("name", "description")
    @classmethod
    def not_empty(cls, value: str) -> str:
        """Reject empty names and descriptions.

        Args:
            value (str): the field value.
        """
        if not value.strip():
            raise ValueError("must not be empty")
        return value

    @field_validator("parameters")
    @classmethod
    def valid_parameter_names(
            cls, value: dict[str, ParameterSpec]) -> dict[str, ParameterSpec]:
        """Reject empty parameter names.

        Args:
            value (dict[str, ParameterSpec]): the parameters.
        """
        if any(not key.strip() for key in value):
            raise ValueError("empty parameter name")
        return value


class FunctionCallResult(BaseModel):
    """One entry of the output file."""

    model_config = ConfigDict(extra="forbid")

    prompt: str
    name: str
    parameters: dict[str, int | float | str | bool]


def check_result(result: FunctionCallResult, function: FunctionDef) -> None:
    """Check that a result matches the schema of its function exactly.

    Args:
        result (FunctionCallResult): the generated call.
        function (FunctionDef): the definition of the called function.

    Raises:
        ValidationInputError: if a key or a type does not match.
    """
    expected = set(function.parameters)
    if set(result.parameters) != expected:
        raise ValidationInputError(
            f"Error : parameters of {function.name} must be "
            f"{sorted(expected)}, got {sorted(result.parameters)}")
    for key, spec in function.parameters.items():
        value: Any = result.parameters[key]
        kind = spec.kind
        ok = {
            Type.NUMBER: isinstance(value, float),
            Type.INTEGER: isinstance(value, int)
            and not isinstance(value, bool),
            Type.STRING: isinstance(value, str),
            Type.BOOLEAN: isinstance(value, bool),
            Type.UNKNOWN: True,
        }[kind]
        if not ok:
            raise ValidationInputError(
                f"Error : parameter '{key}' of {function.name} should be "
                f"a {spec.type}, got {value!r}")
