"""Token-level constraints used by the constrained decoder.

A *segment* describes one variable part of the JSON we want to produce (the
function name, a number, a string, a boolean...).  At every step it tells the
decoder which token ids keep the output valid, and whether the segment may
end here.  Everything else gets a logit of ``-inf`` in the decoder.
"""

import re
from abc import ABC, abstractmethod
from collections.abc import Sequence

import numpy as np

from .vocab import IntArray, Vocabulary

_EMPTY: IntArray = np.array([], dtype=np.int64)

_INT_PREFIX = re.compile(r"-?(?:0|[1-9][0-9]*)?")
_INT_DONE = re.compile(r"-?(?:0|[1-9][0-9]*)")
_NUM_PREFIX = re.compile(r"-?(?:(?:0|[1-9][0-9]*)(?:\.[0-9]*)?)?")
_NUM_DONE = re.compile(r"-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?")
_DIGITS = re.compile(r"[0-9]+")


class Segment(ABC):
    """One constrained part of the output."""

    def __init__(self, vocab: Vocabulary) -> None:
        """Store the vocabulary and start empty.

        Args:
            vocab (Vocabulary): the token tables.
        """
        self.vocab = vocab
        self.text = ""

    def reset(self) -> None:
        """Forget everything generated so far."""
        self.text = ""

    def advance(self, token_id: int) -> None:
        """Record that a token was chosen.

        Args:
            token_id (int): the chosen token.
        """
        self.text += self.vocab.text(token_id)

    @abstractmethod
    def candidates(self) -> IntArray:
        """Return the ids of tokens that keep the segment valid."""

    @abstractmethod
    def can_stop(self) -> bool:
        """Return whether the string can end in its current state."""


class ChoiceSegment(Segment):
    """The text must be exactly one of a fixed set of strings."""

    def __init__(self, vocab: Vocabulary, options: Sequence[str]) -> None:
        """Remember the allowed strings.

        Args:
            vocab (Vocabulary): the token tables.
            options (Sequence[str]): the allowed strings.
        """
        super().__init__(vocab)
        self.options = list(dict.fromkeys(options))
        self._cache: dict[str, IntArray] = {}

    def candidates(self) -> IntArray:
        """Return the tokens that extend the text towards an option."""
        cached = self._cache.get(self.text)
        if cached is not None:
            return cached
        size = len(self.text)
        remainders = [o[size:] for o in self.options
                      if o.startswith(self.text) and len(o) > size]
        found: list[int] = []
        for first in {r[0] for r in remainders}:
            for token_id in self.vocab.tokens_starting_with(first):
                piece = self.vocab.text(token_id)
                if any(r.startswith(piece) for r in remainders):
                    found.append(token_id)
        result = np.array(sorted(found), dtype=np.int64)
        self._cache[self.text] = result
        return result

    def can_stop(self) -> bool:
        """Return True when the text is exactly one of the options."""
        return self.text in self.options


class NumberSegment(Segment):
    """A JSON number (or integer) following the JSON grammar."""

    def __init__(self, vocab: Vocabulary, integer: bool,
                 max_chars: int = 24) -> None:
        """Choose between integers and floating point numbers.

        Args:
            vocab (Vocabulary): the token tables.
            integer (bool): if True, no decimal point is allowed.
            max_chars (int): safety limit on the length of the number.
        """
        super().__init__(vocab)
        self.max_chars = max_chars
        self._prefix = _INT_PREFIX if integer else _NUM_PREFIX
        self._done = _INT_DONE if integer else _NUM_DONE
        self._cache: dict[str, IntArray] = {}

    def candidates(self) -> IntArray:
        """Return the tokens that keep a valid number prefix."""
        cached = self._cache.get(self.text)
        if cached is not None:
            return cached
        too_long = len(self.text) >= self.max_chars
        if too_long and self._done.fullmatch(self.text):
            result = _EMPTY
        else:
            found = []
            for token_id in self.vocab.numeric_ids.tolist():
                piece = self.vocab.text(token_id)
                if too_long and not _DIGITS.fullmatch(piece):
                    continue
                if self._prefix.fullmatch(self.text + piece):
                    found.append(token_id)
            result = np.array(found, dtype=np.int64)
        self._cache[self.text] = result
        return result

    def can_stop(self) -> bool:
        """Return True when the text is a complete number."""
        return self._done.fullmatch(self.text) is not None


class StringSegment(Segment):
    """The inside of a JSON string (without the surrounding quotes)."""

    def __init__(self, vocab: Vocabulary, max_tokens: int = 96) -> None:
        """Set the length limit.

        Args:
            vocab (Vocabulary): the token tables.
            max_tokens (int): safety limit on the number of tokens.
        """
        super().__init__(vocab)
        self.max_tokens = max_tokens
        self.pending = False
        self.count = 0

    def reset(self) -> None:
        """Forget everything generated so far."""
        super().reset()
        self.pending = False
        self.count = 0

    def candidates(self) -> IntArray:
        """Return tokens legal inside a JSON string in the current state."""
        if self.pending:
            return self.vocab.string_pending_ids
        if self.count >= self.max_tokens:
            return _EMPTY
        return self.vocab.string_free_ids

    def can_stop(self) -> bool:
        """Return whether the string can end in its current state."""
        return not self.pending

    def advance(self, token_id: int) -> None:
        """Record a token and track a possible pending escape.

        Args:
            token_id (int): the chosen token.
        """
        self.pending = self.vocab.pending_after(token_id, self.pending)
        self.count += 1
        super().advance(token_id)
