"""Lossless prompt decomposition and reviewed, ordered block manifests."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict, dataclass

from .cases import _text, parse_json
from .core import _ID

_LINE = re.compile(r"([^\r\n]*)(?:\r\n?|\n|$)")
_FENCE = re.compile(r" {0,3}(`{3,}|~{3,})(.*)")
_HEADING = re.compile(r" {0,3}(#{1,6})(?:[ \t]+(.*)|$)")
_REQUIRED = re.compile(
    r"\b(?:must|mandatory|required|never|always|do not|don't|forbidden|prohibited)\b"
    r"|必须|不得|禁止|务必|严禁|必填|不可省略",
    re.IGNORECASE,
)
_DIRECTIVE = re.compile(
    r"\b(?:constraints?|requirements?|rules?|"
    r"polic(?:y|ies)|safety|privacy|output format|response format|format)\b"
    r"|要求|约束|规则|安全|隐私|格式",
    re.IGNORECASE,
)
_TASK = re.compile(
    r"\b(?:instructions?|tasks?|goals?|system|output)\b|任务|指令|目标|输出",
    re.IGNORECASE,
)


def _lines(text):
    """Yield (start, end, line), treating each fenced region as one opaque line."""
    fence = None
    start = 0
    for match in _LINE.finditer(text):
        if match.start() == len(text):
            break
        line = match[1]
        if match.start() == 0:
            line = line.removeprefix("\ufeff")
        if fence is not None:
            close = line.rstrip(" \t")
            marker = close.lstrip(" ")
            if (
                len(close) - len(marker) <= 3
                and len(marker) >= len(fence)
                and not marker.strip(fence[0])
            ):
                yield start, match.end(1), None
                fence = None
            continue
        opening = _FENCE.fullmatch(line)
        if opening and (opening[1][0] == "~" or "`" not in opening[2]):
            fence, start = opening[1], match.start()
        else:
            yield match.start(), match.end(1), line
    if fence is not None:
        yield start, len(text), None


@dataclass(frozen=True, repr=False)
class Block:
    id: str
    text: str
    locked: bool


@dataclass(frozen=True, repr=False)
class PromptBlocks:
    """Immutable source slices. Only unlocked blocks consume mask bits."""

    blocks: tuple[Block, ...]

    def __post_init__(self):
        if not isinstance(self.blocks, tuple) or not self.blocks:
            raise ValueError("Expected a nonempty tuple of blocks.")
        ids = set()
        boundaries = []
        previous = None
        merge_risk = False
        offset = 0
        for block in self.blocks:
            if not isinstance(block, Block):
                raise TypeError("Expected a Block for each source slice.")
            if not isinstance(block.id, str) or not _ID.fullmatch(block.id):
                raise ValueError(f"Block IDs must match {_ID.pattern}.")
            if block.id in ids:
                raise ValueError("Block IDs must be unique.")
            ids.add(block.id)
            _text(block.text, "block")
            if type(block.locked) is not bool:
                raise ValueError("Each block needs a boolean locked value.")
            if previous is None and not block.locked:
                raise ValueError("Keep the first block locked.")
            # A run of removable blocks can expose any earlier block back
            # to the most recent lock. Check all possible joins in one pass.
            if merge_risk and not block.text[0].isspace():
                raise ValueError(
                    "Removing blocks could join text. Keep a space or newline "
                    "at the start of each following block."
                )
            if (
                previous
                and previous.text.endswith("\r")
                and block.text.startswith("\n")
            ):
                raise ValueError("Keep each CRLF line ending intact.")
            if block.locked:
                merge_risk = False
            elif not previous.text[-1].isspace():
                merge_risk = True
            previous = block
            offset += len(block.text)
            boundaries.append(offset)
        source = "".join(b.text for b in self.blocks)
        index = 0
        for start, end, line in _lines(source):
            if line is None:
                while boundaries[index] <= start:
                    index += 1
                if boundaries[index] < end:
                    raise ValueError("Keep each fenced code block intact.")

    @classmethod
    def from_dict(cls, data: dict) -> PromptBlocks:
        """Validate edited JSON without silently filling in missing locks."""
        if (
            not isinstance(data, dict)
            or set(data) != {"blocks"}
            or not isinstance(data["blocks"], list)
        ):
            raise ValueError("Expected an object with a blocks list.")
        blocks = []
        for row in data["blocks"]:
            if not isinstance(row, dict) or set(row) != {"id", "text", "locked"}:
                raise ValueError("Each block needs exactly id, text and locked.")
            blocks.append(Block(**row))
        return cls(tuple(blocks))

    @classmethod
    def from_json(cls, text: str) -> PromptBlocks:
        return cls.from_dict(parse_json(text))

    def to_dict(self) -> dict:
        """Return an editable copy containing the full source text."""
        return {"blocks": [asdict(b) for b in self.blocks]}

    @property
    def fingerprint(self) -> str:
        canonical = json.dumps(
            self.to_dict(), ensure_ascii=False, separators=(",", ":")
        )
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    @property
    def fields(self) -> tuple[str, ...]:
        return tuple(b.id for b in self.blocks if not b.locked)

    @property
    def locked(self) -> tuple[str, ...]:
        return tuple(b.id for b in self.blocks if b.locked)

    @property
    def costs(self) -> dict[str, int]:
        return {b.id: len(b.text) for b in self.blocks if not b.locked}

    def prompt(self, mask: str) -> str:
        n = len(self.fields)
        if not isinstance(mask, str) or len(mask) != n or set(mask) - {"0", "1"}:
            raise ValueError(f"Expected a {n}-character binary mask.")
        bits = iter(mask)
        return "".join(b.text for b in self.blocks if b.locked or next(bits) == "1")


def decompose(text: str) -> PromptBlocks:
    """Suggest paragraph and Markdown section boundaries for human review."""
    _text(text, "prompt")
    blocks = []
    headings = []
    start = last = 0
    locked = True
    blank = indented = mandatory_section = False

    for _, end, line in _lines(text):
        if line is not None and not line.strip():
            blank = True
            continue
        heading = _HEADING.fullmatch(line) if line else None
        code = line is not None and line.startswith(("    ", "\t"))
        # A standalone "Rules:" label can introduce several plain paragraphs.
        label_line = line and not code and line.rstrip().endswith((":", "："))
        paragraph = (
            blank
            and not headings
            and not (indented and code)
            and (not mandatory_section or label_line)
        )
        if last and (heading or paragraph):
            # Leave all separator characters with the following slice.
            blocks.append(Block(f"b{len(blocks) + 1:02d}", text[start:last], locked))
            start = last
            locked = False
        if heading:
            level = len(heading[1])
            label = heading[2] or ""
            while headings and headings[-1][0] >= level:
                headings.pop()
            required = bool(
                (headings and headings[-1][1])
                or _REQUIRED.search(label)
                or _DIRECTIVE.search(label)
            )
            headings.append((level, required))
            locked = locked or required or bool(_TASK.search(label))
        elif line and not code:
            label, sep, _ = line.replace("：", ":").partition(":")
            if label_line and not headings:
                mandatory_section = bool(
                    _REQUIRED.search(label) or _DIRECTIVE.search(label)
                )
            if _REQUIRED.search(line) or (
                sep and (_DIRECTIVE.search(label) or _TASK.search(label))
            ):
                locked = True
        last = end
        indented = code
        blank = False
    blocks.append(Block(f"b{len(blocks) + 1:02d}", text[start:], locked))
    return PromptBlocks(tuple(blocks))
