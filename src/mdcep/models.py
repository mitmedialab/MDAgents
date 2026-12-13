"""Immutable data records for the MDAgents CEP system."""
from dataclasses import dataclass
from typing import Mapping, Optional, Tuple

VALID_DIFFICULTIES = ("basic", "intermediate", "advanced")

@dataclass(frozen=True)
class MedicalCase:
    """One immutable medical question to be routed and answered.

    Requires:
        case_id is a non-empty string.
        question is a non-blank string.
        options maps at least 2 non-empty string keys (e.g. "A")
        to non-empty string answer texts.
        image_path is None or a non-empty string.
    Ensures:
        The object never changes after construction.
        len(self.options) >= 2.
        The caller's dict is copied, so later changes to it have no effect here.
    Raises:
        TypeError: if a field has the wrong type.
        ValueError: if a field is empty, blank, or there are fewer than 2 options.
    """
    case_id: str
    question: str
    options: Tuple[Tuple[str, str], ...]
    image_path: Optional[str] = None

    def __post_init__(self):
        if not isinstance(self.case_id, str):
            raise TypeError("case_id must be a string")
        if not self.case_id.strip():
            raise ValueError("case_id must not be empty")

        if not isinstance(self.question, str):
            raise TypeError("question must be a string")
        if not self.question.strip():
            raise ValueError("question must not be blank")

        if not isinstance(self.options, Mapping):
            raise TypeError("options must be a mapping like {'A': 'text'}")
        pairs = tuple(self.options.items())          # defensive copy in
        if len(pairs) < 2:
            raise ValueError("a case needs at least 2 options")
        for key, text in pairs:
            if not isinstance(key, str) or not isinstance(text, str):
                raise TypeError("option keys and texts must be strings")
            if not key.strip() or not text.strip():
                raise ValueError("option keys and texts must not be empty")
        object.__setattr__(self, "options", pairs)

        if self.image_path is not None:
            if not isinstance(self.image_path, str):
                raise TypeError("image_path must be a string or None")
            if not self.image_path.strip():
                raise ValueError("image_path must not be empty")

        assert len(self.options) >= 2                # postcondition check

    def options_dict(self) -> dict:
        """Return the options as a new dict.

        Ensures: the result is a fresh copy; changing it never affects this case.
        """
        return dict(self.options)                    # defensive copy out


    VALID_DIFFICULTIES = ("basic", "intermediate", "advanced")


@dataclass(frozen=True)
class DecisionRecord:
    """Immutable record of the decision made for one medical case.

    Requires:
        case_id is a non-empty string.
        difficulty is exactly "basic", "intermediate" or "advanced".
        members is a non-empty list or tuple of strings (agent roles).
        If difficulty is "basic", members has exactly one element.
        answer is a non-blank string.
    Ensures:
        The object never changes after construction.
        members is stored as a tuple copy of the caller's sequence.
    Raises:
        TypeError: if a field has the wrong type.
        ValueError: if a field is empty or blank, difficulty is unknown,
            or a basic decision has more than one member.
    """
    case_id: str
    difficulty: str
    members: Tuple[str, ...]
    answer: str

    def __post_init__(self):
        if not isinstance(self.case_id, str):
            raise TypeError("case_id must be a string")
        if not self.case_id.strip():
            raise ValueError("case_id must not be empty")

        if not isinstance(self.difficulty, str):
            raise TypeError("difficulty must be a string")
        if self.difficulty not in VALID_DIFFICULTIES:
            raise ValueError(f"difficulty must be one of {VALID_DIFFICULTIES}")

        if not isinstance(self.members, (list, tuple)):
            raise TypeError("members must be a list or tuple of strings")
        team = tuple(self.members)                   # defensive copy in
        for member in team:
            if not isinstance(member, str):
                raise TypeError("every member must be a string")
        if len(team) == 0:
            raise ValueError("a decision needs at least one member")
        if self.difficulty == "basic" and len(team) != 1:
            raise ValueError("a basic decision uses exactly one agent")
        object.__setattr__(self, "members", team)

        if not isinstance(self.answer, str):
            raise TypeError("answer must be a string")
        if not self.answer.strip():
            raise ValueError("answer must not be blank")

        assert len(self.members) >= 1                # postcondition check

    def members_list(self) -> list:
        """Return the members as a new list.

        Ensures: the result is a fresh copy; changing it never affects this record.
        """
        return list(self.members)                    # defensive copy out