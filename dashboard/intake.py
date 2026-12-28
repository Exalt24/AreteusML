"""Turning what a person pastes or uploads into messages, and making tables safe to download."""

from __future__ import annotations

import csv
import re
from io import StringIO
from itertools import islice

import pandas as pd
from options import MAX_CHARS, MAX_MESSAGES

# A first line of up to three of these words is a heading of a one column CSV and not a message.
HEADING_WORDS = set(
    [
        "message",
        "messages",
        "msg",
        "customer",
        "client",
        "query",
        "queries",
        "question",
        "body",
        "utterance",
        "text",
        "description",
        "content",
        "comment",
        "comments",
        "ticket",
        "email",
        "inquiry",
        "enquiry",
        "chat",
        "feedback",
        "complaint",
        "request",
    ]
)
MAX_UPLOAD_BYTES = 2 * 1024 * 1024
# A file within the byte limit can still name so many columns that reading it stalls every visitor.
MAX_COLUMNS = 200


SPLIT_ADVICE = "That file is split by semicolons or tabs. Save it as a comma separated CSV."


def is_heading(line: str) -> bool:
    words = re.split(r"[\s_\-]+", line.strip().lower())
    return 0 < len(words) <= 3 and all(word in HEADING_WORDS for word in words)


def split_like_a_table(heading: str, values: list[str]) -> bool:
    """Semicolons or tabs that cut the first line into names, or every line into the same number of parts."""
    for mark in (";", "\t"):
        parts = heading.split(mark)
        if len(parts) < 2:
            continue
        if any(is_heading(part) for part in parts):
            return True
        if values and all(value.count(mark) == len(parts) - 1 for value in values):
            return True
    return False


SIGNED_NUMBER = re.compile(r"[+-](\d+( \d+)*|\d{1,3}(,\d{3})+)(\.\d+)?")  # phone numbers have spaces


def spreadsheet_safe(value):
    """A spreadsheet runs a cell that starts like a formula, so such text gets a leading quote.

    A signed number runs nothing and is left alone, so amounts and phone numbers come back as they went in.
    """
    if not isinstance(value, str):
        return value
    if value.startswith(("=", "+", "-", "@", "\t", "\r")) and not SIGNED_NUMBER.fullmatch(value):
        value = "'" + value
    # The table's own CSV button does not quote a lone carriage return, which would start a new cell.
    return value.replace("\r\n", "\n").replace("\r", "\n")


def split_messages(text: str, one_per_line: bool) -> list[str]:
    """The messages in the box: the whole text, or one per non-blank line."""
    if one_per_line:
        return [line.strip() for line in text.splitlines() if line.strip()]
    return [text.strip()] if text.strip() else []


def messages_from_file(name: str, data: bytes) -> list[str]:
    """Messages from an uploaded .txt (one per line) or .csv (a `text` column, else the first column)."""
    return read_upload(name, data)[0]


def _decode(data: bytes) -> str:
    """UTF-8, or the Windows encoding that Excel's plain "CSV" option writes."""
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        # Control bytes mean a binary or UTF-16 file, which the Windows encoding would turn into nonsense.
        if not any(byte < 32 and byte not in (9, 10, 13) for byte in data):
            try:
                return data.decode("cp1252")
            except UnicodeDecodeError:
                pass
        raise ValueError("That file is not plain text. Save it as UTF-8 text or CSV and add it again.") from exc


def too_wide(text: str) -> bool:
    """Whether the heading row or the first row under it has more columns than a message file needs."""
    rows = (row for row in csv.reader(StringIO(text)) if row)
    try:
        return any(len(row) > MAX_COLUMNS for row in islice(rows, 2))
    except csv.Error:  # a huge cell or a stray quote: the table reader words that one
        return False


def unreadable(text: str, otherwise: str) -> str:
    """Why a CSV would not parse: a file split by semicolons or tabs is named as that, whatever its commas."""
    heading = next((line for line in text.splitlines() if line.strip()), "")
    if "," not in heading and (";" in heading or "\t" in heading):
        return SPLIT_ADVICE
    return otherwise


def read_upload(name: str, data: bytes) -> tuple[list[str], pd.DataFrame | None]:
    """The messages in a file, and a CSV's other columns for the same rows, so they can be given back."""
    if len(data) > MAX_UPLOAD_BYTES:
        raise ValueError("That file is over 2 MB. Split it and add one part at a time.")
    if name.lower().endswith((".xlsx", ".xls")):
        raise ValueError("That is an Excel file. In Excel use Save As, pick CSV UTF-8, and add that file.")
    decoded = _decode(data)
    if name.lower().endswith(".csv"):
        if too_wide(decoded):
            raise ValueError(f"That CSV has over {MAX_COLUMNS} columns. Keep the message column, then add it again.")
        try:
            frame = pd.read_csv(StringIO(decoded), dtype=str, keep_default_na=False)
        except pd.errors.EmptyDataError as exc:
            raise ValueError(
                "That file is empty. Start from the template and put one message on each line under text."
            ) from exc
        except pd.errors.ParserError as exc:
            advice = (
                "That CSV could not be read. Start from the template, put each message that has a comma in double "
                "quotes, and add it again."
            )
            raise ValueError(unreadable(decoded, advice)) from exc
        if not isinstance(frame.index, pd.RangeIndex):  # an unquoted comma shifted the columns
            advice = (
                "Some lines in that CSV have a comma outside quotes. Put each message in double quotes, "
                "or add it as a .txt file."
            )
            raise ValueError(unreadable(decoded, advice))
        named = {str(c).strip().lower(): c for c in frame.columns}
        others = None
        if "text" in named:
            column = named["text"]
            kept = frame[frame[column].str.strip() != ""]
            values = list(kept[column])
            others = kept.drop(columns=[column]).reset_index(drop=True)
        elif len(frame.columns) == 1:
            heading = str(frame.columns[0]).strip()
            values = list(frame.iloc[:, 0].dropna())
            if split_like_a_table(heading, values):
                raise ValueError(SPLIT_ADVICE)
            if not is_heading(heading):
                values = [heading, *values]  # no heading row: the first line is a message too
        else:
            raise ValueError("That CSV has several columns and none is named text. Rename the message column to text.")
        return [str(v).strip() for v in values if str(v).strip()], others
    return split_messages(decoded, one_per_line=True), None


def with_file_columns(table: pd.DataFrame, others: pd.DataFrame | None) -> pd.DataFrame:
    """The results with the uploaded file's own columns beside them, matched by place in the file."""
    if others is None or len(others.columns) == 0 or len(others) != len(table):
        return table
    theirs = others.iloc[table["row"] - 1].reset_index(drop=True)
    names = list(table.columns)
    for column in theirs.columns:
        name = spreadsheet_safe(str(column))
        while name in names:  # the table refuses two columns with one name
            name = f"file {name}"
        names.append(name)
    theirs.columns = names[len(table.columns) :]
    return pd.concat([table.reset_index(drop=True), theirs], axis=1)


def check_messages(messages: list[str]) -> str | None:
    """One sentence naming the first problem and its fix, or None when every message can be sent."""
    if not messages:
        return "Please type or paste a message first, or press one of the examples."
    if len(messages) > MAX_MESSAGES:
        return (
            f"That is {len(messages)} messages and the limit is {MAX_MESSAGES} at once. "
            "Split the list and send it in parts."
        )
    for number, message in enumerate(messages, 1):
        if len(message) > MAX_CHARS:
            return (
                f"Message {number} (blank lines are not counted) is over {MAX_CHARS:,} characters. "
                "Shorten it and press Predict again."
            )
    return None
