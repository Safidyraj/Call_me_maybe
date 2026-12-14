"""Vocabulary handling used by the constrained decoder.

The vocabulary file of the model maps byte-level BPE token strings
(for example ``"Ġthe"``) to ids.  This module rebuilds the real text of
every token from that file, so the decoder never needs the SDK decode
and can reason about which tokens are legal at each generation step.
"""

import json
import re

import numpy as np
from numpy.typing import NDArray

IntArray = NDArray[np.int64]

_NUMERIC = re.compile(r"[0-9.\-]+")
_PLAIN_STRING = re.compile(r'[^"\\\x00-\x1f]*')
_ESCAPES = frozenset('"\\/bfnrt')


class VocabularyError(Exception):
    """Raised when the vocabulary file cannot be loaded or used."""


def bytes_to_unicode() -> dict[int, str]:
    """Return the GPT-2 style byte -> printable character table.

    Returns:
        dict[int, str]: maps each byte value (0-255) to the unicode character
        used to represent it inside the vocabulary file.
    """
    printable = (list(range(ord("!"), ord("~") + 1))
                 + list(range(ord("¡"), ord("¬") + 1))
                 + list(range(ord("®"), ord("ÿ") + 1)))
    chars = printable[:]
    extra = 0
    for byte in range(256):
        if byte not in printable:
            printable.append(byte)
            chars.append(256 + extra)
            extra += 1
    return {b: chr(c) for b, c in zip(printable, chars)}


def scan_string_fragment(fragment: str, pending: bool) -> bool | None:
    """Check that a fragment can appear inside a JSON string.

    Args:
        fragment (str): the text of a token.
        pending (bool): True if the previous token ended on a lone backslash.

    Returns:
        bool | None: None if the fragment is illegal inside a JSON string,
        otherwise whether it ends on a lone backslash.
    """
    for char in fragment:
        if pending:
            if char not in _ESCAPES:
                return None
            pending = False
        elif char == "\\":
            pending = True
        elif char == '"' or ord(char) < 0x20:
            return None
    return pending


class Vocabulary:
    """Token id <-> text tables plus precomputed token classes."""

    def __init__(self, vocab_path: str) -> None:
        """Load the vocabulary file and build the token classes.

        Args:
            vocab_path (str): path returned by ``get_path_to_vocab_file``.

        Raises:
            VocabularyError: if the file is missing, unreadable or malformed.
        """
        try:
            with open(vocab_path, "r", encoding="utf-8") as file:
                raw = json.load(file)
        except (OSError, json.JSONDecodeError) as error:
            raise VocabularyError(
                f"Error : cannot read vocabulary '{vocab_path}': {error}"
            ) from error
        if not isinstance(raw, dict) or not raw:
            raise VocabularyError("Error : the vocabulary file is empty or "
                                  "is not a JSON object")
        if not all(isinstance(i, int) and i >= 0 for i in raw.values()):
            raise VocabularyError("Error : the vocabulary must map tokens "
                                  "to non-negative integer ids")

        self._char_to_byte = {c: b for b, c in bytes_to_unicode().items()}
        self.tokens: list[str | None] = [None] * (max(raw.values()) + 1)
        for token, token_id in raw.items():
            self.tokens[token_id] = self._token_to_text(token)

        self._by_text: dict[str, int] = {}
        self._by_first_char: dict[str, list[int]] = {}
        numeric: list[int] = []
        free_ids: list[int] = []
        pending_ids: list[int] = []
        self._after_free: dict[int, bool] = {}
        self._after_pending: dict[int, bool] = {}

        for token_id, text in enumerate(self.tokens):
            if not text:
                continue
            self._by_text[text] = token_id
            self._by_first_char.setdefault(text[0], []).append(token_id)
            if _NUMERIC.fullmatch(text):
                numeric.append(token_id)
            if _PLAIN_STRING.fullmatch(text):
                free_ids.append(token_id)
                self._after_free[token_id] = False
            else:
                after = scan_string_fragment(text, False)
                if after is not None:
                    free_ids.append(token_id)
                    self._after_free[token_id] = after
            if text[0] in _ESCAPES:
                after = scan_string_fragment(text, True)
                if after is not None:
                    pending_ids.append(token_id)
                    self._after_pending[token_id] = after

        self.numeric_ids: IntArray = np.array(numeric, dtype=np.int64)
        self.string_free_ids: IntArray = np.array(free_ids, dtype=np.int64)
        self.string_pending_ids: IntArray = np.array(pending_ids,
                                                     dtype=np.int64)

    def _token_to_text(self, token: str) -> str | None:
        """Convert a vocabulary entry to the text it stands for.

        Args:
            token (str): the raw entry of the vocabulary file.

        Returns:
            str | None: the real text, or None when the token is special or
            only a fragment of a multi-byte character.
        """
        if token.startswith("<|") and token.endswith("|>"):
            return None
        if all(char in self._char_to_byte for char in token):
            data = bytes(self._char_to_byte[char] for char in token)
            try:
                return data.decode("utf-8")
            except UnicodeDecodeError:
                return None
        return token.replace("▁", " ")

    def text(self, token_id: int) -> str:
        """Return the text of a token ('' for unusable tokens).

        Args:
            token_id (int): the token id.
        """
        if 0 <= token_id < len(self.tokens):
            return self.tokens[token_id] or ""
        return ""

    def decode(self, token_ids: list[int]) -> str:
        """Decode ids to text, using only the vocabulary file.

        Args:
            token_ids (list[int]): the token ids.
        """
        return "".join(self.text(i) for i in token_ids)

    def tokens_starting_with(self, char: str) -> list[int]:
        """Return the ids of all tokens whose text starts with ``char``.

        Args:
            char (str): a single character.
        """
        return self._by_first_char.get(char, [])

    def ids_for_text(self, text: str) -> IntArray:
        """Return the id of the token that is exactly ``text`` (if any).

        Args:
            text (str): the exact text of the wanted token.
        """
        token_id = self._by_text.get(text)
        if token_id is None:
            return np.array([], dtype=np.int64)
        return np.array([token_id], dtype=np.int64)

    def pending_after(self, token_id: int, pending: bool) -> bool:
        """Say whether a string token leaves a lone backslash behind.

        Args:
            token_id (int): a token that is legal in the given state.
            pending (bool): True if a backslash was already pending.
        """
        table = self._after_pending if pending else self._after_free
        return table.get(token_id, False)
