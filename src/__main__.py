"""Entry point: ``uv run python -m src``."""

import json
import sys
from pathlib import Path

from colorama import Fore, Style, init
from pydantic import ValidationError

from .generator import FunctionCaller, GenerationError
from .models_validator import ValidationInputError
from .parser import Parse
from .visualizer import Visualizer
from .vocab import Vocabulary, VocabularyError

init(autoreset=True)


def write_output(path: Path, results: list[dict[str, object]]) -> None:
    """Write the results file, creating the parent directory if needed.

    Args:
        path (Path): the output file.
        results (list[dict[str, object]]): the entries to write.

    Raises:
        ValidationInputError: if the path is not a ``.json`` file or
        cannot be written.
    """
    # Parse.check_out_put_path(str(path))
    if path.is_dir():
        raise ValidationInputError(
            f"Error : '{path}' is a directory, not a file")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as file:
            json.dump(results, file, indent=2, ensure_ascii=False)
            file.write("\n")
    except OSError as error:
        raise ValidationInputError(
            f"Error : cannot write '{path}': {error}") from error


def run() -> int:
    """Run the whole pipeline.

    Returns:
        int: the exit code (0 on success).
    """
    parser = Parse()
    parser.parse()
    assert parser.args is not None
    for warning in parser.warnings:
        print(f"{Fore.YELLOW}Warning: {warning}")
    from llm_sdk import Small_LLM_Model

    model = Small_LLM_Model(parser.args.model)
    vocab = Vocabulary(model.get_path_to_vocab_file())
    visualizer = Visualizer() if parser.args.visualize else None
    caller = FunctionCaller(model, parser.functions, vocab, visualizer)

    results: list[dict[str, object]] = []
    failures = 0
    total = len(parser.prompts)
    for number, item in enumerate(parser.prompts, start=1):
        try:
            call = caller.call(item.prompt)
        except GenerationError as error:
            failures += 1
            print(f"{Fore.RED}[{number}/{total}] failed: {error}")
            continue
        results.append(call.model_dump())
        print(f"{Style.BRIGHT}[{number}/{total}]{Style.RESET_ALL} "
              f"{Fore.BLUE}{call.prompt!r}{Style.RESET_ALL} -> "
              f"{Fore.GREEN}{call.name}{Style.RESET_ALL} "
              f"{call.parameters}")

    write_output(Path(parser.args.output), results)
    print(f"{Fore.CYAN}{len(results)}/{total} calls written to "
          f"{parser.args.output}")
    return 1 if failures else 0


def main() -> None:
    """Run the program and turn every error into a clear message."""
    try:
        code = run()
    except KeyboardInterrupt:
        print(f"{Fore.YELLOW}Program interrupted")
        code = 130
    except (ValidationInputError, VocabularyError) as error:
        print(f"{Fore.RED}{error}")
        code = 1
    except ValidationError as error:
        print(f"{Fore.RED}Error : invalid data: {error}")
        code = 1
    except Exception as error:
        print(f"{Fore.RED}Error : {type(error).__name__}: {error}")
        code = 1
    sys.exit(code)


if __name__ == "__main__":
    main()
