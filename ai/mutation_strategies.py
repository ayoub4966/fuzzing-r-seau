"""Independent mutation strategies for the LOGIN wire format."""

import random
from typing import Dict, Protocol


DEFAULT_FIELD_LENGTH_LIMIT = 100
MAX_MUTATED_FIELD_LENGTH = 4096


class MutationStrategy(Protocol):
    """Contract implemented by each independently selectable strategy."""

    name: str

    def mutate(
        self,
        username: str,
        password: str,
        rng: random.Random,
        max_field_length: int,
    ) -> bytes:
        """Return one complete LOGIN payload."""


def build_login_payload(username: str, password: str) -> bytes:
    """Build the project's LOGIN request without changing its wire format."""
    if not isinstance(username, str) or not isinstance(password, str):
        raise TypeError("LOGIN fields must be strings.")
    return "LOGIN|{}|{}\n".format(username, password).encode("utf-8")


def _validate_limit(max_field_length: int) -> None:
    if (
        isinstance(max_field_length, bool)
        or not isinstance(max_field_length, int)
        or not 1 <= max_field_length <= MAX_MUTATED_FIELD_LENGTH
    ):
        raise ValueError(
            "max_field_length must be between 1 and {}.".format(
                MAX_MUTATED_FIELD_LENGTH
            )
        )


def _field_for(rng: random.Random, username: str, password: str):
    field_name = rng.choice(("username", "password"))
    value = username if field_name == "username" else password
    return field_name, value


class LengthMutationStrategy:
    """Exercise short, long, and near-limit field lengths."""

    name = "length"

    def mutate(self, username, password, rng, max_field_length):
        _validate_limit(max_field_length)
        field_name, original = _field_for(rng, username, password)
        lengths = (
            0,
            1,
            max(1, max_field_length // 2),
            max(0, max_field_length - 1),
            max_field_length,
            min(max_field_length + 1, MAX_MUTATED_FIELD_LENGTH),
            min(max_field_length * 2, MAX_MUTATED_FIELD_LENGTH),
        )
        fill = original[:1] or ("a" if field_name == "username" else "0")
        mutated = fill * rng.choice(lengths)
        if field_name == "username":
            username = mutated
        else:
            password = mutated
        return build_login_payload(username, password)


class BoundaryValueMutationStrategy:
    """Use empty, minimal, exact-limit, and just-over-limit values."""

    name = "boundary"

    def mutate(self, username, password, rng, max_field_length):
        _validate_limit(max_field_length)
        field_name, original = _field_for(rng, username, password)
        limit = max_field_length
        values = (
            "",
            "a",
            "0",
            original[:1],
            "a" * max(0, limit - 1),
            "b" * limit,
            "c" * min(limit + 1, MAX_MUTATED_FIELD_LENGTH),
        )
        mutated = rng.choice(values)
        if field_name == "username":
            username = mutated
        else:
            password = mutated
        return build_login_payload(username, password)


class CharacterMutationStrategy:
    """Insert representative letters, digits, symbols, Unicode, and controls."""

    name = "character"
    _CHARACTERS = ("A", "7", "!", "é", "\x00", "\t", "\r", "\n", "|")

    def mutate(self, username, password, rng, max_field_length):
        _validate_limit(max_field_length)
        field_name, original = _field_for(rng, username, password)
        character = rng.choice(self._CHARACTERS)
        index = rng.randrange(len(original) + 1)
        mutated = (original[:index] + character + original[index:])[
            :MAX_MUTATED_FIELD_LENGTH
        ]
        if field_name == "username":
            username = mutated
        else:
            password = mutated
        return build_login_payload(username, password)


class SeparatorMutationStrategy:
    """Remove, duplicate, or replace LOGIN separators and reorder fields."""

    name = "separator"

    def mutate(self, username, password, rng, max_field_length):
        _validate_limit(max_field_length)
        variants = (
            "LOGIN{}|{}\n".format(username, password),
            "LOGIN||{}|{}\n".format(username, password),
            "LOGIN;{}|{}\n".format(username, password),
            "LOGIN|{}|{}\n".format(password, username),
        )
        return rng.choice(variants).encode("utf-8")


class RepetitionMutationStrategy:
    """Repeat a field's characters or short sequences."""

    name = "repetition"

    def mutate(self, username, password, rng, max_field_length):
        _validate_limit(max_field_length)
        field_name, original = _field_for(rng, username, password)
        unit = original[: min(4, len(original))] or (
            "a" if field_name == "username" else "0"
        )
        repeat_count = rng.choice((2, 4, 16, max(2, max_field_length)))
        mutated = (unit * repeat_count)[:MAX_MUTATED_FIELD_LENGTH]
        if field_name == "username":
            username = mutated
        else:
            password = mutated
        return build_login_payload(username, password)


class TypeSubstitutionMutationStrategy:
    """Substitute letters and digits while retaining mixed-value cases."""

    name = "type_substitution"
    _LETTER_TO_DIGIT = {"a": "4", "e": "3", "i": "1", "o": "0", "s": "5"}
    _DIGITS = "23456789"
    _LETTERS = "abcdefgh"

    def mutate(self, username, password, rng, max_field_length):
        _validate_limit(max_field_length)
        field_name, original = _field_for(rng, username, password)
        mode = rng.choice(("letters_to_digits", "digits_to_letters", "mixed"))
        output = []
        for index, character in enumerate(original):
            is_alpha = character.isalpha() and character.isascii()
            is_digit = character.isdigit() and character.isascii()
            substitute = (
                (is_alpha and mode in ("letters_to_digits", "mixed"))
                or (is_digit and mode in ("digits_to_letters", "mixed"))
            )
            if not substitute:
                output.append(character)
            elif is_alpha:
                output.append(
                    self._LETTER_TO_DIGIT.get(
                        character.lower(),
                        rng.choice(self._DIGITS),
                    )
                )
            else:
                output.append(rng.choice(self._LETTERS))

        mutated = "".join(output)
        if mutated == original:
            if original and original[0].isdigit():
                mutated = rng.choice(self._LETTERS) + original[1:]
            else:
                mutated = "4" + original[1:]
        mutated = mutated[:MAX_MUTATED_FIELD_LENGTH]
        if field_name == "username":
            username = mutated
        else:
            password = mutated
        return build_login_payload(username, password)


def default_strategies() -> Dict[str, MutationStrategy]:
    """Return fresh instances of the six built-in LOGIN strategies."""
    strategies = (
        LengthMutationStrategy(),
        BoundaryValueMutationStrategy(),
        CharacterMutationStrategy(),
        SeparatorMutationStrategy(),
        RepetitionMutationStrategy(),
        TypeSubstitutionMutationStrategy(),
    )
    return {strategy.name: strategy for strategy in strategies}
