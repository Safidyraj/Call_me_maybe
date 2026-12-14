"""Step by step display of the constrained decoding."""

from colorama import Fore, Style
from pydantic import BaseModel


class Visualizer(BaseModel):
    """Print what the decoder does at every generation step."""

    steps: int = 0

    def token(self, text: str, allowed: int, chosen: str,
              free_choice: str | None) -> None:
        """Show one generated token.

        Args:
            text (str): the value generated before this token.
            allowed (int): number of tokens allowed by the constraint.
            chosen (str): the text of the chosen token.
            free_choice (str | None): the token the model would have picked
            without any constraint, or None if the model was not called.
        """
        self.steps += 1
        line = (f"  step {self.steps:>3} | value {text!r} | allowed "
                f"{allowed:>6} | {Fore.GREEN}chosen {chosen!r}"
                f"{Style.RESET_ALL}")
        if free_choice is None:
            line += f" | {Fore.CYAN}forced, model not called"
        elif free_choice != chosen:
            line += f" | {Fore.YELLOW}unconstrained: {free_choice!r}"
        print(line + Style.RESET_ALL)

    def stop(self, value: str) -> None:
        """Show that a value is complete.

        Args:
            value (str): the final value.
        """
        print(f"  {Fore.BLUE}value complete: {value!r}{Style.RESET_ALL}")
