"""Turning what a person pastes or uploads into messages, and making tables safe to download."""

from __future__ import annotations

import re

import pandas as pd
from options import MAX_CHARS, MAX_MESSAGES

# First lines of a one column CSV that are a heading and not a message.
HEADINGS = ("message", "messages", "customer message", "query", "customer query", "question", "body", "utterance")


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


def read_upload(name: str, data: bytes) -> tuple[list[str], pd.DataFrame | None]:
    """The messages in a file, and a CSV's other columns for the same rows, so they can be given back."""
    try:
        decoded = data.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ValueError("That file is not plain text. Save it as UTF-8 text or CSV and add it again.") from exc
    if name.lower().endswith(".csv"):
        from io import StringIO

        try:
            frame = pd.read_csv(StringIO(decoded), dtype=str, keep_default_na=False)
        except (pd.errors.ParserError, pd.errors.EmptyDataError) as exc:
            raise ValueError(
                "That CSV could not be read. Start from the template, put each message that has a comma in double "
                "quotes, and add it again."
            ) from exc
        if not isinstance(frame.index, pd.RangeIndex):  # an unquoted comma shifted the columns
            raise ValueError(
                "Some lines in that CSV have a comma outside quotes. Put each message in double quotes, "
                "or add it as a .txt file."
            )
        named = {str(c).strip().lower(): c for c in frame.columns}
        others = None
        if "text" in named:
            column = named["text"]
            kept = frame[frame[column].str.strip() != ""]
            values = list(kept[column])
            others = kept.drop(columns=[column]).reset_index(drop=True)
        elif len(frame.columns) == 1:
            heading = str(frame.columns[0]).strip()
            parts = [p.strip().lower() for p in re.split(r"[;\t]", heading)]
            if len(parts) > 1 and any(p == "text" or p in HEADINGS for p in parts):
                raise ValueError("That file is split by semicolons or tabs. Save it as a comma separated CSV.")
            values = list(frame.iloc[:, 0].dropna())
            if heading.lower() not in HEADINGS:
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
            return f"Message {number} is over {MAX_CHARS:,} characters. Shorten it and press Predict again."
    return None
