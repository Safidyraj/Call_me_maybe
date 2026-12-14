"""Token-by-token generation of one constrained value.

A ``SegmentRunner`` generates the text of one ``Segment`` (a function name,
a string, a number...) with the LLM.  Before the best token is selected, every
token the segment forbids is masked out, so the value is always valid.
"""

from typing import Any, Protocol

import numpy as np

from .constraints import Segment, StringSegment
from .visualizer import Visualizer
from .vocab import IntArray, Vocabulary

MAX_STEPS = 512
MAX_LOOP_BLOCK = 12
MIN_LOOP_REPEATS = 3


class GenerationError(Exception):
    """Raised when no valid output can be generated for a prompt."""


class LanguageModel(Protocol):
    """The part of ``Small_LLM_Model`` used by the generator."""

    def encode(self, text: str) -> Any:
        """Return the ``input_ids`` tensor of a text (shape 1 x n)."""

    def get_logits_from_input_ids(self, input_ids: list[int]) -> list[float]:
        """Return the logits of the next token."""


class SegmentRunner:
    """Generate constrained values, one token at a time."""

    def __init__(self, model: LanguageModel, vocab: Vocabulary,
                 visualizer: Visualizer | None = None) -> None:
        """Keep what the generation needs.

        Args:
            model (LanguageModel): the LLM wrapper.
            vocab (Vocabulary): the token tables.
            visualizer (Visualizer | None): shows every step if given.
        """
        self.model = model
        self.vocab = vocab
        self.visualizer = visualizer
        self._stop_cache: dict[str, IntArray] = {}

    def run(self, ids: list[int], segment: Segment,
            next_char: str) -> str:
        """Generate one constrained value, token by token.

        Args:
            ids (list[int]): the context; generated tokens are appended.
            segment (Segment): the constraint to apply.
            next_char (str): the first character written right after the
            value, used to let the model decide when the value is over.

        Returns:
            str: the generated text.

        Raises:
            GenerationError: if the constraint leaves no valid token.
        """
        segment.reset()
        """ Every token that *starts* with the closing character ends the
        # value: the model naturally writes '",' or '"}}' as ONE token, and
        # accepting only the bare '"' made it loop instead of stopping. """
        stop_ids = self._stop_ids(next_char)
        stop_set = set(stop_ids.tolist())
        generated: list[int] = []
        for _ in range(MAX_STEPS):
            allowed = segment.candidates()
            stoppable = segment.can_stop()
            if allowed.size == 0:
                if stoppable:
                    return self._finish(segment)
                raise GenerationError("no valid token to continue "
                                      f"after {segment.text!r}")
            free_choice: str | None = None
            if allowed.size == 1 and not stoppable:
                chosen = int(allowed[0])
            else:
                logits = np.asarray(
                    self.model.get_logits_from_input_ids(ids),
                    dtype=np.float64)
                pool = (np.concatenate((allowed, stop_ids))
                        if stoppable else allowed)
                chosen = int(pool[int(np.argmax(logits[pool]))])
                if (stoppable and chosen in stop_set
                        and chosen not in set(allowed.tolist())):
                    return self._finish(segment)
                if self.visualizer is not None:
                    free_choice = self.vocab.text(int(np.argmax(logits)))
            if self.visualizer is not None:
                self.visualizer.token(segment.text, int(allowed.size),
                                      self.vocab.text(chosen), free_choice)
            segment.advance(chosen)
            ids.append(chosen)
            generated.append(chosen)
            if isinstance(segment, StringSegment):
                cut = self._repeated_tail(generated)
                if cut:
                    self._drop_tail(segment, ids, generated, cut)
                    if segment.can_stop():
                        return self._finish(segment)
        raise GenerationError("value too long")

    def _stop_ids(self, next_char: str) -> IntArray:
        """Return the ids of the tokens that can end a value.

        Args:
            next_char (str): the character written right after the value.
        """
        cached = self._stop_cache.get(next_char)
        if cached is None:
            cached = np.array(self.vocab.tokens_starting_with(next_char),
                              dtype=np.int64)
            self._stop_cache[next_char] = cached
        return cached

    @staticmethod
    def _repeated_tail(tokens: list[int]) -> int:
        """Detect a block of tokens repeated at the end (a generation loop).

        Args:
            tokens (list[int]): the tokens generated for the current value.

        Returns:
            int: how many trailing tokens to remove so that only one copy of
            the repeated block remains, or 0 if there is no loop.
        """
        for size in range(1, MAX_LOOP_BLOCK + 1):
            if len(tokens) < size * MIN_LOOP_REPEATS:
                break
            block = tokens[-size:]
            repeats = 1
            while (len(tokens) >= size * (repeats + 1)
                   and tokens[-size * (repeats + 1):-size * repeats] == block):
                repeats += 1
            if repeats >= MIN_LOOP_REPEATS and size * repeats >= 6:
                return size * (repeats - 1)
        return 0

    def _drop_tail(self, segment: StringSegment, ids: list[int],
                   generated: list[int], count: int) -> None:
        """Remove the last ``count`` generated tokens (a loop) everywhere.

        Args:
            segment (StringSegment): the segment being generated.
            ids (list[int]): the model context.
            generated (list[int]): the tokens generated for this segment.
            count (int): how many tokens to remove.
        """
        removed = "".join(self.vocab.text(i) for i in generated[-count:])
        segment.text = segment.text[:len(segment.text) - len(removed)]
        segment.pending = False
        del generated[-count:]
        del ids[-count:]

    def _finish(self, segment: Segment) -> str:
        """Return the value of a completed segment, and show it if asked.

        Args:
            segment (Segment): the completed segment.

        Returns:
            str: the generated text.
        """
        if self.visualizer is not None:
            self.visualizer.stop(segment.text)
        return segment.text
