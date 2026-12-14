"""Command line and input file parsing."""

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from .models_validator import FunctionDef, PromptTest, ValidationInputError


class Parse:
    """Read the command line arguments and the two input files."""

    def __init__(self) -> None:
        """Create an empty parser.

        Attributes:
            prompts (list[PromptTest]): the validated prompts.
            functions (list[FunctionDef]): the validated functions.
            warnings (list[str]): non-fatal problems found in the inputs.
            args (argparse.Namespace | None): the parsed arguments.
        """
        self.prompts: list[PromptTest] = []
        self.functions: list[FunctionDef] = []
        self.warnings: list[str] = []
        self.args: argparse.Namespace | None = None

    def arg_parse(self, argv: Sequence[str] | None = None
                  ) -> argparse.Namespace:
        """Parse the command line arguments.

        Args:
            argv (Sequence[str] | None): arguments (default: sys.argv).
        """
        parser = argparse.ArgumentParser(
            prog="python -m src",
            description="Translate natural language prompts into function "
                        "calls with constrained decoding.")
        parser.add_argument(
            "--functions_definition", type=str,
            default="data/input/functions_definition.json",
            help="path of the functions definition file")
        parser.add_argument(
            "--input", type=str,
            default="data/input/function_calling_tests.json",
            help="path of the prompts file")
        parser.add_argument(
            "--output", type=str,
            default="data/output/function_calling_results.json",
            help="path of the results file")
        parser.add_argument(
            "--model", type=str, default="Qwen/Qwen3-0.6B",
            help="name of the model to use")
        parser.add_argument(
            "--visualize", action="store_true",
            help="show every step of the constrained decoding")
        self.args = parser.parse_args(argv)
        return self.args

    @staticmethod
    def check_output_path(path: str) -> None:
        """Check that the output file is a ``.json`` file.

        Args:
            path (str): the output file given by ``--output``.

        Raises:
            ValidationInputError: if the file name does not end with
            ``.json`` (any other extension, or none, is refused).
        """
        if Path(path).suffix.lower() != ".json":
            raise ValidationInputError(
                f"Error : output file '{path}' must have a .json extension")

    @staticmethod
    def load_json_list(path: str) -> list[Any]:
        """Load a JSON file that must contain an array.

        Args:
            path (str): the file to read.

        Raises:
            ValidationInputError: if the file is missing, unreadable, not
            valid JSON or not an array.
        """
        try:
            with open(path, "r", encoding="utf-8") as file:
                data = json.load(file)
        except (OSError, UnicodeDecodeError) as error:
            raise ValidationInputError(
                f"Error : cannot read '{path}': {error}") from error
        except json.JSONDecodeError as error:
            raise ValidationInputError(
                f"Error : '{path}' is not valid JSON: {error}") from error
        if not isinstance(data, list):
            raise ValidationInputError(
                f"Error : '{path}' must contain a JSON array")
        return data

    def parse_prompt(self, path: str) -> None:
        """Validate the prompts; invalid entries are skipped with a warning.

        Args:
            path (str): the prompts file.
        """
        self.prompts = []
        for index, item in enumerate(self.load_json_list(path)):
            try:
                self.prompts.append(PromptTest.model_validate(item))
            except ValidationError:
                self.warnings.append(
                    f"prompt #{index} skipped: expected an object with a "
                    "non-empty string 'prompt'")

    def parse_func_def(self, path: str) -> None:
        """Validate the function definitions.

        Args:
            path (str): the functions definition file.

        Raises:
            ValidationInputError: if a definition is invalid, if two
            functions share a name or if there is no function at all.
        """
        self.functions = []
        for index, item in enumerate(self.load_json_list(path)):
            try:
                self.functions.append(FunctionDef.model_validate(item))
            except ValidationError as error:
                raise ValidationInputError(
                    f"Error : invalid function #{index} in '{path}': "
                    f"{error.errors()[0]['msg']} "
                    f"({'.'.join(str(p) for p in error.errors()[0]['loc'])})"
                ) from error
        names = [f.name for f in self.functions]
        if not names:
            raise ValidationInputError(
                f"Error : no function defined in '{path}'")
        if len(set(names)) != len(names):
            raise ValidationInputError(
                f"Error : duplicate function name in '{path}'")

    def parse(self, argv: Sequence[str] | None = None) -> None:
        """Parse the arguments, then both input files.

        Args:
            argv (Sequence[str] | None): arguments (default: sys.argv).
        """
        args = self.arg_parse(argv)
        self.check_output_path(args.output)
        self.parse_func_def(args.functions_definition)
        self.parse_prompt(args.input)
