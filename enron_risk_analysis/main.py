#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Enron internal risk and anomalous behavior analysis pipeline.

This script supports three input shapes:
1. CSV / Excel tables with flexible column names.
2. Raw maildir folders that contain RFC822-style email files.
3. ZIP archives that contain either a table file or a maildir tree.

The analysis produces cleaned data, communication edges, user features,
network metrics, anomaly detection outputs, text keyword summaries, PNG charts,
and a Markdown report.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
import tarfile
import warnings
from collections import Counter, defaultdict
from email import policy
from email.parser import BytesParser
from email.utils import getaddresses
from io import BytesIO
from pathlib import Path, PurePosixPath
from typing import Iterable
from zipfile import BadZipFile, ZipFile

import matplotlib

matplotlib.use("Agg")

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import networkx as nx
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import IsolationForest
from sklearn.feature_extraction.text import CountVectorizer, ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.preprocessing import StandardScaler


CANONICAL_FIELDS = ["from", "to", "cc", "bcc", "date", "subject", "body", "folder", "message_id"]

FIELD_ALIASES = {
    "from": ["from", "sender", "sender_email", "from_email", "from_address", "author"],
    "to": ["to", "recipient", "recipients", "receiver", "receivers", "to_email", "to_address"],
    "cc": ["cc", "carbon_copy", "copy_to", "cc_email"],
    "bcc": ["bcc", "blind_copy", "bcc_email"],
    "date": ["date", "sent_date", "timestamp", "datetime", "time", "sent_time"],
    "subject": ["subject", "title", "email_subject"],
    "body": ["body", "content", "message_body", "email_body", "text", "message_text"],
    "folder": ["folder", "mail_folder", "mailbox", "file", "path", "filename", "source_file"],
    "message_id": ["message_id", "message-id", "messageid", "id", "mid", "email_id"],
}

RAW_MESSAGE_ALIASES = {
    "message",
    "raw_message",
    "rawmessage",
    "email",
    "email_message",
    "mime",
    "mime_message",
    "rfc822",
}

RISK_KEYWORDS = [
    "legal",
    "lawsuit",
    "investigation",
    "court",
    "fraud",
    "deal",
    "payment",
    "bonus",
    "stock",
    "confidential",
    "secret",
    "delete",
    "shred",
    "destroy",
    "evidence",
    "audit",
    "regulator",
    "sec",
]

CUSTOM_STOP_WORDS = set(ENGLISH_STOP_WORDS).union(
    {
        "enron",
        "ect",
        "hou",
        "com",
        "www",
        "http",
        "https",
        "subject",
        "message",
        "email",
        "mail",
        "forwarded",
        "original",
        "sent",
        "received",
        "cc",
        "bcc",
        "pm",
        "am",
    }
)

EMAIL_RE = re.compile(r"[A-Za-z0-9._%+\-']+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}")
RISK_RE = re.compile(r"\b(?:" + "|".join(re.escape(k) for k in RISK_KEYWORDS) + r")\b", re.IGNORECASE)


FONT_FAMILY = ["Aptos", "Inter", "Segoe UI", "DejaVu Sans", "Arial", "sans-serif"]
MONO_FONT_FAMILY = ["Consolas", "DejaVu Sans Mono", "Menlo", "monospace"]

TOKENS = {
    "surface": "#FCFCFD",
    "panel": "#FFFFFF",
    "ink": "#1F2430",
    "muted": "#6F768A",
    "grid": "#E6E8F0",
    "axis": "#D7DBE7",
}

NEUTRAL_MARKS = {
    "open": TOKENS["panel"],
    "xlight": "#F4F5F7",
    "light": "#E2E5EA",
    "base": "#C5CAD3",
    "mid": "#7A828F",
    "dark": "#464C55",
}

COLOR_FAMILIES = {
    "blue": {"open": TOKENS["panel"], "xlight": "#EAF1FE", "light": "#CEDFFE", "base": "#A3BEFA", "mid": "#5477C4", "dark": "#2E4780"},
    "gold": {"open": TOKENS["panel"], "xlight": "#FFF4C2", "light": "#FFEA8F", "base": "#FFE15B", "mid": "#B8A037", "dark": "#736422"},
    "orange": {"open": TOKENS["panel"], "xlight": "#FFEDDE", "light": "#FFBDA1", "base": "#F0986E", "mid": "#CC6F47", "dark": "#804126"},
    "olive": {"open": TOKENS["panel"], "xlight": "#D8ECBD", "light": "#BEEB96", "base": "#A3D576", "mid": "#71B436", "dark": "#386411"},
    "pink": {"open": TOKENS["panel"], "xlight": "#FCDAD6", "light": "#F5BACC", "base": "#F390CA", "mid": "#BD569B", "dark": "#8A3A6F"},
}


def log(message: str) -> None:
    print(f"[enron-risk-analysis] {message}", flush=True)


def normalize_column_name(name: object) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(name).strip().lower())


def first_existing_column(df: pd.DataFrame, aliases: Iterable[str]) -> str | None:
    normalized = {normalize_column_name(col): col for col in df.columns}
    for alias in aliases:
        hit = normalized.get(normalize_column_name(alias))
        if hit is not None:
            return hit
    return None


def read_csv_with_fallback(source: Path | BytesIO) -> pd.DataFrame:
    encodings = ["utf-8-sig", "utf-8", "gb18030", "latin1", "cp1252"]
    last_error: Exception | None = None
    for encoding in encodings:
        try:
            if hasattr(source, "seek"):
                source.seek(0)
            return pd.read_csv(source, encoding=encoding, low_memory=False)
        except UnicodeDecodeError as exc:
            last_error = exc
    raise last_error or ValueError("Unable to read CSV input.")


def read_table_file(path: Path) -> pd.DataFrame:
    suffix = path.suffix.lower()
    if suffix in {".csv", ".txt", ".tsv"}:
        if suffix == ".tsv":
            return pd.read_csv(path, sep="\t", encoding="utf-8-sig", low_memory=False)
        return read_csv_with_fallback(path)
    if suffix in {".xlsx", ".xls"}:
        return pd.read_excel(path)
    raise ValueError(f"Unsupported table file type: {suffix}")


def read_table_from_zip(zf: ZipFile, member: str) -> pd.DataFrame:
    suffix = Path(member).suffix.lower()
    data = BytesIO(zf.read(member))
    if suffix in {".csv", ".txt"}:
        return read_csv_with_fallback(data)
    if suffix == ".tsv":
        return pd.read_csv(data, sep="\t", encoding="utf-8-sig", low_memory=False)
    if suffix in {".xlsx", ".xls"}:
        return pd.read_excel(data)
    raise ValueError(f"Unsupported table file type in zip: {member}")


def strip_html(text: str) -> str:
    text = re.sub(r"(?is)<(script|style).*?>.*?</\1>", " ", text)
    text = re.sub(r"(?s)<[^>]+>", " ", text)
    text = re.sub(r"&nbsp;|&amp;|&lt;|&gt;", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def decode_email_part(part) -> str:
    try:
        content = part.get_content()
        if isinstance(content, str):
            return content
    except Exception:
        pass

    payload = part.get_payload(decode=True)
    if payload is None:
        payload = part.get_payload()
        if isinstance(payload, str):
            return payload
        return ""
    charset = part.get_content_charset() or "utf-8"
    try:
        return payload.decode(charset, errors="replace")
    except LookupError:
        return payload.decode("utf-8", errors="replace")


def extract_message_body(msg) -> str:
    plain_parts: list[str] = []
    html_parts: list[str] = []

    if msg.is_multipart():
        for part in msg.walk():
            if part.get_content_maintype() == "multipart":
                continue
            if part.get_content_disposition() == "attachment":
                continue
            content_type = part.get_content_type()
            decoded = decode_email_part(part)
            if not decoded:
                continue
            if content_type == "text/plain":
                plain_parts.append(decoded)
            elif content_type == "text/html":
                html_parts.append(strip_html(decoded))
    else:
        decoded = decode_email_part(msg)
        if msg.get_content_type() == "text/html":
            html_parts.append(strip_html(decoded))
        else:
            plain_parts.append(decoded)

    return "\n".join(part.strip() for part in (plain_parts or html_parts) if part and part.strip())


def infer_folder_from_path(path_text: str) -> str:
    normalized = path_text.replace("\\", "/")
    parts = [p for p in PurePosixPath(normalized).parts if p not in {"", "."}]
    lowered = [p.lower() for p in parts]
    if "maildir" in lowered:
        parts = parts[lowered.index("maildir") + 1 :]
    if len(parts) >= 3:
        return "/".join(parts[1:-1])
    if len(parts) >= 2:
        return parts[-2]
    return ""


def parse_email_bytes(raw: bytes, source_path: str = "") -> dict[str, str]:
    msg = BytesParser(policy=policy.default).parsebytes(raw)
    return {
        "from": str(msg.get("From", "") or ""),
        "to": str(msg.get("To", "") or ""),
        "cc": str(msg.get("Cc", "") or ""),
        "bcc": str(msg.get("Bcc", "") or ""),
        "date": str(msg.get("Date", "") or ""),
        "subject": str(msg.get("Subject", "") or ""),
        "body": extract_message_body(msg),
        "folder": infer_folder_from_path(source_path),
        "message_id": str(msg.get("Message-ID", "") or msg.get("Message-Id", "") or ""),
    }


def parse_email_text(raw: object, source_path: str = "") -> dict[str, str]:
    if pd.isna(raw):
        raw = ""
    return parse_email_bytes(str(raw).encode("utf-8", errors="replace"), source_path=source_path)


def should_skip_zip_member(name: str) -> bool:
    p = PurePosixPath(name)
    if not p.name or p.name.startswith("."):
        return True
    suffix = p.suffix.lower()
    return suffix in {".pdf", ".jpg", ".jpeg", ".png", ".gif", ".zip", ".tar", ".gz", ".7z"}


def split_addresses(value: object) -> list[str]:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return []
    text = str(value).replace("\r", " ").replace("\n", " ").strip()
    if not text or text.lower() in {"nan", "none", "null"}:
        return []

    found = EMAIL_RE.findall(text)
    if not found:
        normalized_text = text.replace(";", ",")
        parsed = [addr for _, addr in getaddresses([normalized_text]) if addr]
        found = [addr for addr in parsed if addr and addr.lower() not in {"none", "nan"}]

    cleaned: list[str] = []
    seen: set[str] = set()
    for addr in found:
        addr = addr.strip().strip("<>[]'\"").lower()
        if not addr or addr in seen:
            continue
        if "@" not in addr and (" " in addr or len(addr) <= 1):
            continue
        seen.add(addr)
        cleaned.append(addr)
    return cleaned


def canonical_sender(value: object) -> str:
    addresses = split_addresses(value)
    return addresses[0] if addresses else ""


def canonical_address_list(value: object) -> str:
    return ";".join(split_addresses(value))


def adapt_table_columns(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Map varied table field names to the canonical email schema.

    The mapping uses normalized column names, so columns such as `Message-ID`,
    `message_id`, and `message id` all match `message_id`. If a table contains
    a raw MIME/RFC822 message column, such as Kaggle's Enron `message` field,
    the parser extracts headers and body from that column and fills missing
    canonical fields.
    """
    metadata: dict = {"source_type": "table", "field_mapping": {}, "raw_message_column": None}
    output = pd.DataFrame(index=df.index)

    for field in CANONICAL_FIELDS:
        actual = first_existing_column(df, FIELD_ALIASES[field])
        metadata["field_mapping"][field] = actual or ""
        output[field] = df[actual] if actual is not None else ""

    raw_col = first_existing_column(df, RAW_MESSAGE_ALIASES)
    if raw_col is not None:
        metadata["raw_message_column"] = raw_col
        source_col = first_existing_column(df, FIELD_ALIASES["folder"])
        source_values = df[source_col] if source_col is not None else pd.Series([""] * len(df), index=df.index)
        parsed_records = []
        for i, raw_value in enumerate(df[raw_col]):
            source_path = str(source_values.iloc[i]) if i < len(source_values) else ""
            try:
                parsed_records.append(parse_email_text(raw_value, source_path=source_path))
            except Exception:
                parsed_records.append({field: "" for field in CANONICAL_FIELDS})
        parsed = pd.DataFrame(parsed_records, index=df.index)
        for field in CANONICAL_FIELDS:
            current = output[field].fillna("").astype(str).str.strip()
            parsed_values = parsed[field].fillna("").astype(str).str.strip()
            if field == "body" and metadata["field_mapping"].get("body") == raw_col:
                output[field] = parsed_values.where(parsed_values.ne(""), current)
            else:
                output[field] = current.where(current.ne(""), parsed_values)

    return output, metadata


def parse_maildir_folder(input_path: Path, max_emails: int | None = None) -> tuple[pd.DataFrame, dict]:
    records: list[dict[str, str]] = []
    parse_errors = 0
    files = [p for p in input_path.rglob("*") if p.is_file() and not p.name.startswith(".")]

    for path in files:
        if max_emails is not None and len(records) >= max_emails:
            break
        if path.suffix.lower() in {".csv", ".xlsx", ".xls", ".pdf", ".zip", ".jpg", ".png", ".gif"}:
            continue
        try:
            raw = path.read_bytes()
            record = parse_email_bytes(raw, source_path=str(path.relative_to(input_path)))
            if any(record.get(k) for k in ("from", "to", "date", "subject", "body")):
                records.append(record)
        except Exception:
            parse_errors += 1
        if records and len(records) % 25000 == 0:
            log(f"Parsed {len(records):,} raw email files...")

    metadata = {"source_type": "maildir", "raw_files_seen": len(files), "parse_errors": parse_errors}
    return pd.DataFrame(records, columns=CANONICAL_FIELDS), metadata


def parse_tar_stream(fileobj, source_label: str, max_emails: int | None = None) -> tuple[pd.DataFrame, dict]:
    records: list[dict[str, str]] = []
    parse_errors = 0
    members_seen = 0

    with tarfile.open(fileobj=fileobj, mode="r|*") as tf:
        for member in tf:
            if max_emails is not None and len(records) >= max_emails:
                break
            if not member.isfile():
                continue
            members_seen += 1
            if should_skip_zip_member(member.name):
                continue
            extracted = tf.extractfile(member)
            if extracted is None:
                continue
            try:
                raw = extracted.read()
                record = parse_email_bytes(raw, source_path=member.name)
                if any(record.get(k) for k in ("from", "to", "date", "subject", "body")):
                    records.append(record)
            except Exception:
                parse_errors += 1
            if records and len(records) % 25000 == 0:
                log(f"Parsed {len(records):,} raw emails from TAR...")

    metadata = {
        "source_type": "tar_maildir",
        "source_label": source_label,
        "tar_members_seen": members_seen,
        "parse_errors": parse_errors,
    }
    return pd.DataFrame(records, columns=CANONICAL_FIELDS), metadata


def parse_tar_input(input_path: Path, max_emails: int | None = None) -> tuple[pd.DataFrame, dict]:
    with input_path.open("rb") as fh:
        return parse_tar_stream(fh, source_label=str(input_path), max_emails=max_emails)


def parse_zip_input(input_path: Path, max_emails: int | None = None) -> tuple[pd.DataFrame, dict]:
    try:
        with ZipFile(input_path) as zf:
            members = [m for m in zf.namelist() if not m.endswith("/")]
            table_members = [
                m for m in members if Path(m).suffix.lower() in {".csv", ".tsv", ".txt", ".xlsx", ".xls"}
            ]
            if table_members:
                preferred = sorted(table_members, key=lambda m: (0 if Path(m).suffix.lower() in {".csv", ".xlsx"} else 1, len(m)))[0]
                log(f"ZIP contains a table file; reading {preferred}")
                table_df = read_table_from_zip(zf, preferred)
                adapted, metadata = adapt_table_columns(table_df)
                metadata.update({"source_type": "zip_table", "zip_member": preferred})
                return adapted, metadata

            tar_members = [m for m in members if Path(m).suffix.lower() in {".tar", ".tgz", ".gz"}]
            if tar_members:
                preferred_tar = sorted(tar_members, key=len)[0]
                log(f"ZIP contains a TAR archive; streaming {preferred_tar}")
                with zf.open(preferred_tar) as fh:
                    df, metadata = parse_tar_stream(fh, source_label=f"{input_path}!{preferred_tar}", max_emails=max_emails)
                metadata.update({"source_type": "zip_tar_maildir", "zip_member": preferred_tar})
                return df, metadata

            records: list[dict[str, str]] = []
            parse_errors = 0
            raw_members = [m for m in members if not should_skip_zip_member(m)]
            for member in raw_members:
                if max_emails is not None and len(records) >= max_emails:
                    break
                try:
                    raw = zf.read(member)
                    record = parse_email_bytes(raw, source_path=member)
                    if any(record.get(k) for k in ("from", "to", "date", "subject", "body")):
                        records.append(record)
                except Exception:
                    parse_errors += 1
                if records and len(records) % 25000 == 0:
                    log(f"Parsed {len(records):,} raw emails from ZIP...")
            metadata = {
                "source_type": "zip_maildir",
                "zip_members_seen": len(raw_members),
                "parse_errors": parse_errors,
            }
            return pd.DataFrame(records, columns=CANONICAL_FIELDS), metadata
    except BadZipFile as exc:
        raise ValueError(f"Invalid ZIP file: {input_path}") from exc


def load_input_data(input_path: Path, max_emails: int | None = None) -> tuple[pd.DataFrame, dict]:
    if not input_path.exists():
        raise FileNotFoundError(f"Input path does not exist: {input_path}")

    if input_path.is_file():
        suffix = input_path.suffix.lower()
        if suffix in {".csv", ".tsv", ".txt", ".xlsx", ".xls"}:
            df = read_table_file(input_path)
            adapted, metadata = adapt_table_columns(df)
            metadata["input_path"] = str(input_path)
            return adapted, metadata
        if suffix == ".zip":
            df, metadata = parse_zip_input(input_path, max_emails=max_emails)
            metadata["input_path"] = str(input_path)
            return df, metadata
        if suffix in {".tar", ".tgz", ".gz"}:
            df, metadata = parse_tar_input(input_path, max_emails=max_emails)
            metadata["input_path"] = str(input_path)
            return df, metadata
        raise ValueError(f"Unsupported input file type: {suffix}")

    direct_tables = sorted(
        [p for p in input_path.iterdir() if p.is_file() and p.suffix.lower() in {".csv", ".tsv", ".txt", ".xlsx", ".xls"}]
    )
    direct_zips = sorted([p for p in input_path.iterdir() if p.is_file() and p.suffix.lower() == ".zip"])
    if len(direct_tables) == 1:
        log(f"Directory contains one table file; reading {direct_tables[0].name}")
        return load_input_data(direct_tables[0], max_emails=max_emails)
    if len(direct_zips) == 1:
        log(f"Directory contains one ZIP file; reading {direct_zips[0].name}")
        return load_input_data(direct_zips[0], max_emails=max_emails)

    df, metadata = parse_maildir_folder(input_path, max_emails=max_emails)
    metadata["input_path"] = str(input_path)
    return df, metadata


def parse_and_filter_dates(clean: pd.DataFrame, args) -> tuple[pd.DataFrame, dict]:
    metadata: dict = {}
    before = len(clean)
    date_utc = pd.to_datetime(clean["date"], errors="coerce", utc=True)
    metadata["invalid_date_rows"] = int(date_utc.isna().sum())
    clean = clean.loc[date_utc.notna()].copy()
    date_utc = date_utc.loc[clean.index]

    min_dt = pd.Timestamp(args.min_date, tz="UTC") if args.min_date else None
    max_dt = pd.Timestamp(args.max_date, tz="UTC") + pd.Timedelta(days=1) - pd.Timedelta(microseconds=1) if args.max_date else None
    mask = pd.Series(True, index=clean.index)
    if min_dt is not None:
        mask &= date_utc >= min_dt
    if max_dt is not None:
        mask &= date_utc <= max_dt
    metadata["out_of_range_date_rows"] = int((~mask).sum())
    clean = clean.loc[mask].copy()
    date_utc = date_utc.loc[clean.index]

    try:
        local_dt = date_utc.dt.tz_convert(args.timezone)
    except Exception:
        warnings.warn(f"Could not convert timezone to {args.timezone}; using UTC.")
        local_dt = date_utc

    clean["_date_dt"] = local_dt.dt.tz_localize(None)
    clean["date"] = clean["_date_dt"].dt.strftime("%Y-%m-%d %H:%M:%S")
    metadata["date_rows_before_filter"] = before
    metadata["date_rows_after_filter"] = len(clean)
    return clean, metadata


def add_derived_columns(clean: pd.DataFrame, compute_risk_counts: bool = True) -> pd.DataFrame:
    clean = clean.copy()
    clean["_date_dt"] = pd.to_datetime(clean["date"], errors="coerce")
    clean = clean.loc[clean["_date_dt"].notna()].copy()
    clean["_email_row_id"] = np.arange(len(clean))
    clean["_weekday"] = clean["_date_dt"].dt.weekday
    clean["_hour"] = clean["_date_dt"].dt.hour
    clean["_date_day"] = clean["_date_dt"].dt.date.astype(str)
    clean["_date_month"] = clean["_date_dt"].dt.to_period("M").astype(str)
    clean["_is_weekend"] = clean["_weekday"] >= 5
    clean["_is_work_time"] = (clean["_weekday"] < 5) & (clean["_hour"] >= 9) & (clean["_hour"] < 18)
    clean["_is_offhour"] = ~clean["_is_work_time"]
    clean["_subject_len"] = clean["subject"].fillna("").astype(str).str.len()
    clean["_body_len"] = clean["body"].fillna("").astype(str).str.len()
    if compute_risk_counts:
        clean["_risk_keyword_count"] = (
            clean["subject"].fillna("").astype(str) + " " + clean["body"].fillna("").astype(str)
        ).map(lambda text: len(RISK_RE.findall(text)))
    elif "_risk_keyword_count" not in clean.columns:
        clean["_risk_keyword_count"] = 0
    return clean


def clean_email_dataframe(raw: pd.DataFrame, args) -> tuple[pd.DataFrame, dict]:
    metadata: dict = {"raw_rows": int(len(raw))}
    clean = raw.copy()
    for field in CANONICAL_FIELDS:
        if field not in clean.columns:
            clean[field] = ""
        clean[field] = clean[field].fillna("").astype(str)

    for field in ["subject", "body", "folder", "message_id"]:
        clean[field] = clean[field].str.replace("\x00", "", regex=False).str.strip()

    clean["from"] = clean["from"].map(canonical_sender)
    for field in ["to", "cc", "bcc"]:
        clean[field] = clean[field].map(canonical_address_list)

    before_sender = len(clean)
    clean = clean.loc[clean["from"].ne("")].copy()
    metadata["missing_sender_rows_removed"] = int(before_sender - len(clean))

    clean, date_meta = parse_and_filter_dates(clean, args)
    metadata.update(date_meta)

    before_duplicates = len(clean)
    with_message_id = clean["message_id"].str.strip().ne("")
    with_id = clean.loc[with_message_id].drop_duplicates(subset=["message_id"], keep="first")
    without_id = clean.loc[~with_message_id].drop_duplicates(
        subset=["from", "to", "cc", "bcc", "date", "subject", "body"], keep="first"
    )
    clean = pd.concat([with_id, without_id], axis=0).sort_index().reset_index(drop=True)
    metadata["duplicate_rows_removed"] = int(before_duplicates - len(clean))

    clean = add_derived_columns(clean)

    metadata["clean_rows"] = int(len(clean))
    return clean, metadata


def build_email_edges(clean: pd.DataFrame) -> pd.DataFrame:
    records: list[dict] = []
    for _, row in clean.iterrows():
        sender = row["from"]
        message_id = row["message_id"]
        if not message_id:
            message_id = f"row-{row['_email_row_id']}"

        for field, recipient_type in [("to", "to"), ("cc", "cc"), ("bcc", "bcc")]:
            recipients = str(row[field]).split(";") if row[field] else []
            for recipient in recipients:
                recipient = recipient.strip().lower()
                if not recipient or recipient == sender:
                    continue
                records.append(
                    {
                        "message_id": message_id,
                        "date": row["date"],
                        "sender": sender,
                        "recipient": recipient,
                        "recipient_type": recipient_type,
                        "subject": row["subject"],
                        "folder": row["folder"],
                    }
                )
    return pd.DataFrame(
        records, columns=["message_id", "date", "sender", "recipient", "recipient_type", "subject", "folder"]
    )


def compute_basic_stats(clean: pd.DataFrame, edges: pd.DataFrame) -> dict[str, pd.DataFrame | int]:
    users = set(clean["from"].dropna().astype(str))
    if not edges.empty:
        users.update(edges["recipient"].dropna().astype(str))

    top_sent = clean.groupby("from").size().sort_values(ascending=False).head(20).reset_index(name="sent_count")
    if edges.empty:
        top_received = pd.DataFrame(columns=["recipient", "received_count"])
    else:
        top_received = edges.groupby("recipient").size().sort_values(ascending=False).head(20).reset_index(name="received_count")

    monthly = (
        clean.groupby("_date_month").size().reset_index(name="email_count").rename(columns={"_date_month": "month"})
        if not clean.empty
        else pd.DataFrame(columns=["month", "email_count"])
    )
    day_type = (
        clean.assign(day_type=np.where(clean["_is_weekend"], "Weekend", "Weekday"))
        .groupby("day_type")
        .size()
        .reindex(["Weekday", "Weekend"], fill_value=0)
        .reset_index(name="email_count")
    )
    work_time = (
        clean.assign(time_type=np.where(clean["_is_work_time"], "Working time", "Off-hours / weekend"))
        .groupby("time_type")
        .size()
        .reindex(["Working time", "Off-hours / weekend"], fill_value=0)
        .reset_index(name="email_count")
    )

    return {
        "total_emails": int(len(clean)),
        "total_users": int(len(users)),
        "total_edges": int(len(edges)),
        "top_sent": top_sent,
        "top_received": top_received,
        "monthly": monthly,
        "day_type": day_type,
        "work_time": work_time,
    }


def build_user_features(clean: pd.DataFrame, edges: pd.DataFrame) -> pd.DataFrame:
    users: set[str] = set(clean["from"].dropna().astype(str))
    if not edges.empty:
        users.update(edges["recipient"].dropna().astype(str))
        users.update(edges["sender"].dropna().astype(str))
    users = {u for u in users if u}
    features = pd.DataFrame({"user": sorted(users)})

    sent_count = clean.groupby("from").size()
    received_count = edges.groupby("recipient").size() if not edges.empty else pd.Series(dtype=float)
    unique_recipients = edges.groupby("sender")["recipient"].nunique() if not edges.empty else pd.Series(dtype=float)

    contacts: dict[str, set[str]] = defaultdict(set)
    if not edges.empty:
        for sender, recipient in edges[["sender", "recipient"]].itertuples(index=False):
            if sender and recipient:
                contacts[sender].add(recipient)
                contacts[recipient].add(sender)

    active_days: dict[str, set[str]] = defaultdict(set)
    for sender, date_day in clean[["from", "_date_day"]].itertuples(index=False):
        active_days[sender].add(date_day)
    if not edges.empty:
        edge_dates = edges[["sender", "recipient", "date"]].copy()
        edge_dates["_date_day"] = pd.to_datetime(edge_dates["date"], errors="coerce").dt.date.astype(str)
        for sender, recipient, date_day in edge_dates[["sender", "recipient", "_date_day"]].itertuples(index=False):
            if date_day and date_day != "NaT":
                active_days[sender].add(date_day)
                active_days[recipient].add(date_day)

    sent_group = clean.groupby("from")
    weekend_sent = sent_group["_is_weekend"].mean() if not clean.empty else pd.Series(dtype=float)
    offhour_sent = sent_group["_is_offhour"].mean() if not clean.empty else pd.Series(dtype=float)
    subject_avg_len = sent_group["_subject_len"].mean() if not clean.empty else pd.Series(dtype=float)
    body_avg_len = sent_group["_body_len"].mean() if not clean.empty else pd.Series(dtype=float)
    risk_keyword_count = sent_group["_risk_keyword_count"].sum() if not clean.empty else pd.Series(dtype=float)

    features["sent_count"] = features["user"].map(sent_count).fillna(0).astype(int)
    features["received_count"] = features["user"].map(received_count).fillna(0).astype(int)
    features["total_contacts"] = features["user"].map(lambda u: len(contacts.get(u, set()))).astype(int)
    features["active_days"] = features["user"].map(lambda u: len(active_days.get(u, set()))).astype(int)
    features["avg_daily_sent"] = np.where(features["active_days"] > 0, features["sent_count"] / features["active_days"], 0.0)
    features["weekend_ratio"] = features["user"].map(weekend_sent).fillna(0.0)
    features["offhour_ratio"] = features["user"].map(offhour_sent).fillna(0.0)
    features["unique_recipients"] = features["user"].map(unique_recipients).fillna(0).astype(int)
    features["subject_avg_len"] = features["user"].map(subject_avg_len).fillna(0.0)
    features["body_avg_len"] = features["user"].map(body_avg_len).fillna(0.0)
    features["risk_keyword_count"] = features["user"].map(risk_keyword_count).fillna(0).astype(int)
    return features.sort_values(["sent_count", "received_count"], ascending=False).reset_index(drop=True)


def build_network_metrics(edges: pd.DataFrame, users: Iterable[str], centrality_limit: int) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    edge_weights = (
        edges.groupby(["sender", "recipient"]).size().reset_index(name="weight")
        if not edges.empty
        else pd.DataFrame(columns=["sender", "recipient", "weight"])
    )
    graph = nx.DiGraph()
    graph.add_nodes_from([u for u in users if u])
    for sender, recipient, weight in edge_weights[["sender", "recipient", "weight"]].itertuples(index=False):
        graph.add_edge(sender, recipient, weight=int(weight))

    metrics = pd.DataFrame({"user": list(graph.nodes())})
    metrics["degree"] = metrics["user"].map(dict(graph.degree())).fillna(0).astype(int)
    metrics["weighted_degree"] = metrics["user"].map(dict(graph.degree(weight="weight"))).fillna(0).astype(float)
    metrics["in_degree"] = metrics["user"].map(dict(graph.in_degree())).fillna(0).astype(int)
    metrics["out_degree"] = metrics["user"].map(dict(graph.out_degree())).fillna(0).astype(int)

    meta = {
        "nodes": int(graph.number_of_nodes()),
        "edges": int(graph.number_of_edges()),
        "centrality_limit": int(centrality_limit),
        "centrality_scope": "full_graph" if graph.number_of_nodes() <= centrality_limit else "top_weighted_degree_subgraph",
    }

    if graph.number_of_nodes() == 0:
        for col in ["betweenness_centrality", "closeness_centrality", "pagerank"]:
            metrics[col] = []
        return metrics, edge_weights, meta

    if graph.number_of_edges() > 0:
        try:
            pagerank = nx.pagerank(graph, weight="weight", max_iter=200, tol=1e-06)
        except Exception:
            pagerank = {node: 0.0 for node in graph.nodes()}
    else:
        pagerank = {node: 0.0 for node in graph.nodes()}

    top_nodes = (
        metrics.sort_values("weighted_degree", ascending=False)["user"].head(centrality_limit).tolist()
        if graph.number_of_nodes() > centrality_limit
        else list(graph.nodes())
    )
    core_undirected = graph.subgraph(top_nodes).to_undirected()
    if core_undirected.number_of_nodes() > 1 and core_undirected.number_of_edges() > 0:
        try:
            if core_undirected.number_of_nodes() > 1200:
                k = min(500, core_undirected.number_of_nodes())
                betweenness = nx.betweenness_centrality(core_undirected, k=k, normalized=True, seed=42)
                meta["betweenness_method"] = f"approximate_k_{k}"
            else:
                betweenness = nx.betweenness_centrality(core_undirected, normalized=True)
                meta["betweenness_method"] = "exact"
        except Exception:
            betweenness = {node: 0.0 for node in core_undirected.nodes()}
            meta["betweenness_method"] = "failed_default_zero"
        try:
            closeness = nx.closeness_centrality(core_undirected)
        except Exception:
            closeness = {node: 0.0 for node in core_undirected.nodes()}
    else:
        betweenness = {node: 0.0 for node in graph.nodes()}
        closeness = {node: 0.0 for node in graph.nodes()}
        meta["betweenness_method"] = "not_enough_edges"

    metrics["betweenness_centrality"] = metrics["user"].map(betweenness).fillna(0.0)
    metrics["closeness_centrality"] = metrics["user"].map(closeness).fillna(0.0)
    metrics["pagerank"] = metrics["user"].map(pagerank).fillna(0.0)
    metrics = metrics.sort_values(["weighted_degree", "pagerank"], ascending=False).reset_index(drop=True)
    return metrics, edge_weights, meta


def upper_outlier_threshold(series: pd.Series) -> float:
    values = pd.to_numeric(series, errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
    if values.empty:
        return float("inf")
    q1 = values.quantile(0.25)
    q3 = values.quantile(0.75)
    iqr = q3 - q1
    iqr_threshold = q3 + 1.5 * iqr
    std = values.std(ddof=0)
    z_threshold = values.mean() + 3 * std if std > 0 else q3
    return float(max(iqr_threshold, z_threshold))


def build_risk_users(user_features: pd.DataFrame, network_metrics: pd.DataFrame, contamination: float) -> pd.DataFrame:
    combined = user_features.merge(network_metrics, on="user", how="left").fillna(0)

    rule_specs = [
        ("sent_count", "发件量异常高"),
        ("offhour_ratio", "非工作时间邮件比例异常高"),
        ("weekend_ratio", "周末邮件比例异常高"),
        ("total_contacts", "联系人数量异常多"),
        ("weighted_degree", "网络连接强度异常高"),
        ("betweenness_centrality", "桥接中心性异常高"),
        ("pagerank", "PageRank中心性异常高"),
        ("risk_keyword_count", "风险关键词数量异常高"),
    ]
    thresholds = {metric: upper_outlier_threshold(combined[metric]) for metric, _ in rule_specs if metric in combined.columns}

    reasons: list[str] = []
    rule_counts: list[int] = []
    for _, row in combined.iterrows():
        row_reasons: list[str] = []
        for metric, label in rule_specs:
            if metric in thresholds and row.get(metric, 0) > thresholds[metric]:
                row_reasons.append(label)
        reasons.append(";".join(row_reasons))
        rule_counts.append(len(row_reasons))

    combined["stat_rule_count"] = rule_counts
    combined["stat_rule_reasons"] = reasons
    combined["is_stat_anomaly"] = combined["stat_rule_count"] > 0

    feature_cols = [
        "sent_count",
        "received_count",
        "total_contacts",
        "active_days",
        "avg_daily_sent",
        "weekend_ratio",
        "offhour_ratio",
        "unique_recipients",
        "subject_avg_len",
        "body_avg_len",
        "risk_keyword_count",
        "degree",
        "weighted_degree",
        "in_degree",
        "out_degree",
        "betweenness_centrality",
        "closeness_centrality",
        "pagerank",
    ]
    feature_cols = [c for c in feature_cols if c in combined.columns]
    if len(combined) >= 5 and feature_cols:
        x = combined[feature_cols].replace([np.inf, -np.inf], np.nan).fillna(0.0)
        scaled = StandardScaler().fit_transform(x)
        contamination = min(max(float(contamination), 0.001), 0.5)
        model = IsolationForest(n_estimators=200, contamination=contamination, random_state=42, n_jobs=-1)
        labels = model.fit_predict(scaled)
        raw_score = -model.decision_function(scaled)
        combined["anomaly_score"] = raw_score
        combined["is_anomaly"] = labels == -1
    else:
        combined["anomaly_score"] = 0.0
        combined["is_anomaly"] = False

    min_score = combined["anomaly_score"].min() if len(combined) else 0
    max_score = combined["anomaly_score"].max() if len(combined) else 0
    if max_score > min_score:
        combined["anomaly_score_norm"] = (combined["anomaly_score"] - min_score) / (max_score - min_score)
    else:
        combined["anomaly_score_norm"] = 0.0
    combined["risk_score"] = combined["anomaly_score_norm"] + combined["stat_rule_count"] * 0.2
    return combined.sort_values(["risk_score", "anomaly_score"], ascending=False).reset_index(drop=True)


def build_text_outputs(clean: pd.DataFrame, max_tfidf_docs: int) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    metadata: dict = {"keyword_sampled": False, "keyword_docs": 0, "tfidf_sampled": False, "tfidf_docs": 0}
    if clean.empty:
        return (
            pd.DataFrame(columns=["keyword", "count", "tfidf_score"]),
            pd.DataFrame(columns=["keyword", "occurrence_count", "email_count", "user_count"]),
            metadata,
        )

    texts = (clean["subject"].fillna("") + " " + clean["body"].fillna("")).astype(str)
    nonempty = texts[texts.str.strip().ne("")]

    if nonempty.empty:
        top_keywords = pd.DataFrame(columns=["keyword", "count", "tfidf_score"])
    else:
        keyword_texts = nonempty
        if max_tfidf_docs and len(nonempty) > max_tfidf_docs:
            keyword_texts = nonempty.sample(max_tfidf_docs, random_state=42)
            metadata["keyword_sampled"] = True
            metadata["tfidf_sampled"] = True
        metadata["keyword_docs"] = int(len(keyword_texts))
        metadata["tfidf_docs"] = int(len(keyword_texts))

        count_vectorizer = CountVectorizer(
            stop_words=list(CUSTOM_STOP_WORDS),
            max_features=500,
            token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z]{2,}\b",
        )
        count_matrix = count_vectorizer.fit_transform(keyword_texts)
        counts = np.asarray(count_matrix.sum(axis=0)).ravel()
        freq_df = pd.DataFrame({"keyword": count_vectorizer.get_feature_names_out(), "count": counts})

        tfidf_vectorizer = TfidfVectorizer(
            stop_words=list(CUSTOM_STOP_WORDS),
            max_features=500,
            min_df=3 if len(keyword_texts) >= 100 else 1,
            max_df=0.9,
            token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z]{2,}\b",
        )
        try:
            tfidf_matrix = tfidf_vectorizer.fit_transform(keyword_texts)
            tfidf_scores = np.asarray(tfidf_matrix.mean(axis=0)).ravel()
            tfidf_df = pd.DataFrame({"keyword": tfidf_vectorizer.get_feature_names_out(), "tfidf_score": tfidf_scores})
        except ValueError:
            tfidf_df = pd.DataFrame(columns=["keyword", "tfidf_score"])

        top_keywords = (
            freq_df.merge(tfidf_df, on="keyword", how="outer")
            .fillna({"count": 0, "tfidf_score": 0.0})
            .sort_values(["count", "tfidf_score"], ascending=False)
            .head(200)
            .reset_index(drop=True)
        )

    lowered_texts = texts.str.lower()
    risk_rows: list[dict] = []
    for keyword in RISK_KEYWORDS:
        pattern = rf"\b{re.escape(keyword)}\b"
        contains = lowered_texts.str.contains(pattern, regex=True, na=False)
        occurrences = lowered_texts.str.count(pattern).fillna(0).astype(int)
        risk_rows.append(
            {
                "keyword": "SEC" if keyword == "sec" else keyword,
                "occurrence_count": int(occurrences.sum()),
                "email_count": int(contains.sum()),
                "user_count": int(clean.loc[contains, "from"].nunique()),
            }
        )
    risk_stats = pd.DataFrame(risk_rows).sort_values("occurrence_count", ascending=False).reset_index(drop=True)
    return top_keywords, risk_stats, metadata


def use_chart_theme() -> None:
    sns.set_theme(
        style="whitegrid",
        rc={
            "figure.facecolor": TOKENS["surface"],
            "figure.edgecolor": "none",
            "savefig.facecolor": TOKENS["surface"],
            "savefig.edgecolor": "none",
            "axes.facecolor": TOKENS["panel"],
            "axes.edgecolor": TOKENS["axis"],
            "axes.labelcolor": TOKENS["ink"],
            "axes.grid": True,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "grid.color": TOKENS["grid"],
            "grid.linewidth": 0.8,
            "font.family": "sans-serif",
            "font.sans-serif": FONT_FAMILY,
            "font.monospace": MONO_FONT_FAMILY,
            "patch.linewidth": 1.0,
        },
    )


def add_chart_header(fig, ax, title: str, subtitle: str, *, title_width: int = 78, subtitle_width: int = 112) -> None:
    if not title or not subtitle:
        raise ValueError("Every chart needs a non-empty title and subtitle.")
    import textwrap

    wrapped_title = textwrap.fill(str(title), width=title_width, break_long_words=False)
    wrapped_subtitle = textwrap.fill(str(subtitle), width=subtitle_width, break_long_words=False)
    title_lines = wrapped_title.count("\n") + 1
    subtitle_lines = wrapped_subtitle.count("\n") + 1
    ax.set_title("")
    fig.subplots_adjust(top=max(0.62, 0.86 - 0.045 * (title_lines - 1) - 0.032 * (subtitle_lines - 1)))
    left = ax.get_position().x0
    fig.text(
        left,
        0.985,
        wrapped_title,
        ha="left",
        va="top",
        fontsize=13,
        fontweight="semibold",
        color=TOKENS["ink"],
        linespacing=1.08,
    )
    fig.text(
        left,
        0.93 - 0.045 * (title_lines - 1),
        wrapped_subtitle,
        ha="left",
        va="top",
        fontsize=9,
        color=TOKENS["muted"],
        linespacing=1.18,
    )
    sns.despine(ax=ax)


def format_date_axis(ax, *, max_ticks: int = 8) -> None:
    locator = mdates.AutoDateLocator(minticks=3, maxticks=max_ticks)
    ax.xaxis.set_major_locator(locator)
    ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))
    ax.tick_params(axis="x", labelrotation=0)


def save_figure(fig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180, bbox_inches="tight", facecolor=TOKENS["surface"])
    plt.close(fig)


def annotate_horizontal_bars(ax, values: Iterable[float]) -> None:
    max_value = max([float(v) for v in values] + [1.0])
    for patch in ax.patches:
        width = patch.get_width()
        ax.text(
            width + max_value * 0.01,
            patch.get_y() + patch.get_height() / 2,
            f"{width:,.0f}",
            va="center",
            ha="left",
            fontsize=8,
            color=TOKENS["ink"],
        )


def generate_anomaly_score_figure(risk_users: pd.DataFrame, path: Path) -> bool:
    """Render a zoomed Top-20 anomaly chart with exact score labels."""
    if risk_users.empty:
        return False

    use_chart_theme()
    plot_df = risk_users.head(20).sort_values("risk_score", ascending=True)
    fig, ax = plt.subplots(figsize=(10, 7))
    family = COLOR_FAMILIES["orange"]
    sns.barplot(
        data=plot_df,
        x="risk_score",
        y="user",
        color=family["base"],
        edgecolor=family["dark"],
        linewidth=1.0,
        ax=ax,
    )

    min_score = float(plot_df["risk_score"].min())
    max_score = float(plot_df["risk_score"].max())
    score_span = max_score - min_score
    if score_span > 0:
        left_padding = max(score_span * 0.18, abs(min_score) * 0.002, 0.002)
        right_padding = max(score_span * 0.32, abs(max_score) * 0.003, 0.004)
    else:
        left_padding = right_padding = max(abs(max_score) * 0.01, 0.01)
    ax.set_xlim(min_score - left_padding, max_score + right_padding)
    ax.xaxis.set_major_formatter(mticker.FormatStrFormatter("%.3f"))

    label_padding = max(score_span * 0.025, 0.0005)
    for patch in ax.patches:
        score = patch.get_width()
        ax.text(
            score + label_padding,
            patch.get_y() + patch.get_height() / 2,
            f"{score:.3f}",
            va="center",
            ha="left",
            fontsize=8,
            color=TOKENS["ink"],
        )

    ax.set_xlabel("Composite anomaly score (zoomed scale)")
    ax.set_ylabel("User")
    add_chart_header(
        fig,
        ax,
        "Top 20 users by anomaly score",
        "The zoomed axis highlights small score differences; labels show exact composite scores.",
    )
    save_figure(fig, path)
    return True


def generate_communication_network_figure(
    network_metrics: pd.DataFrame,
    edge_weights: pd.DataFrame,
    path: Path,
    network_plot_nodes: int = 100,
) -> bool:
    """Render a readable overview of the strongest links among active users."""
    if network_metrics.empty or edge_weights.empty:
        return False

    use_chart_theme()
    node_count = min(max(int(network_plot_nodes), 1), len(network_metrics))
    top_metrics = network_metrics.sort_values("weighted_degree", ascending=False).head(node_count).copy()
    top_nodes = top_metrics["user"].tolist()
    top_node_set = set(top_nodes)
    plot_edges = edge_weights[
        edge_weights["sender"].isin(top_node_set)
        & edge_weights["recipient"].isin(top_node_set)
        & edge_weights["sender"].ne(edge_weights["recipient"])
    ].copy()
    if plot_edges.empty:
        return False

    # The chart is visually undirected, so merge reciprocal email flows first.
    sender_values = plot_edges["sender"].astype(str).to_numpy()
    recipient_values = plot_edges["recipient"].astype(str).to_numpy()
    undirected_edges = pd.DataFrame(
        {
            "source": np.where(sender_values <= recipient_values, sender_values, recipient_values),
            "target": np.where(sender_values <= recipient_values, recipient_values, sender_values),
            "weight": pd.to_numeric(plot_edges["weight"], errors="coerce").fillna(0).to_numpy(),
        }
    )
    undirected_edges = (
        undirected_edges.groupby(["source", "target"], as_index=False)["weight"]
        .sum()
        .sort_values("weight", ascending=False)
        .reset_index(drop=True)
    )
    if undirected_edges.empty:
        return False

    # Keep enough strong links to preserve the main network structure without
    # restoring the unreadable all-edge hairball.
    strongest_count = min(len(undirected_edges), max(220, int(node_count * 2.8)))
    display_edges = undirected_edges.head(strongest_count)

    graph = nx.Graph()
    for source, target, weight in display_edges[["source", "target", "weight"]].itertuples(index=False):
        graph.add_edge(source, target, weight=float(weight))

    try:
        communities = sorted(
            nx.community.greedy_modularity_communities(graph, weight="weight"),
            key=len,
            reverse=True,
        )
    except Exception:
        communities = [set(top_nodes)]
    community_lookup: dict[str, int] = {}
    for community_index, community in enumerate(communities):
        for node in community:
            community_lookup[node] = community_index
    palette = [
        COLOR_FAMILIES["blue"]["base"],
        COLOR_FAMILIES["orange"]["base"],
        COLOR_FAMILIES["olive"]["base"],
        COLOR_FAMILIES["pink"]["base"],
        COLOR_FAMILIES["gold"]["base"],
        NEUTRAL_MARKS["base"],
    ]
    node_colors = [palette[community_lookup.get(node, 0) % len(palette)] for node in graph.nodes()]

    metric_lookup = top_metrics.set_index("user")["weighted_degree"].to_dict()
    weighted_values = np.array([float(metric_lookup.get(node, 0)) for node in graph.nodes()])
    log_node_values = np.log1p(weighted_values)
    node_span = float(log_node_values.max() - log_node_values.min())
    node_norm = (log_node_values - log_node_values.min()) / node_span if node_span > 0 else np.zeros_like(log_node_values)
    node_sizes = (140 + node_norm * 900).tolist()

    edge_values = np.array([float(data.get("weight", 1)) for _, _, data in graph.edges(data=True)])
    log_edge_values = np.log1p(edge_values)
    edge_span = float(log_edge_values.max() - log_edge_values.min())
    edge_norm = (log_edge_values - log_edge_values.min()) / edge_span if edge_span > 0 else np.zeros_like(log_edge_values)
    edge_widths = (0.45 + edge_norm * 2.2).tolist()

    fig, ax = plt.subplots(figsize=(13.5, 8.5))
    fig.subplots_adjust(left=0.035, right=0.75, top=0.88, bottom=0.04)
    pos = nx.spring_layout(graph, seed=42, k=0.26, iterations=220, weight="weight")
    nx.draw_networkx_edges(
        graph,
        pos,
        ax=ax,
        width=edge_widths,
        alpha=0.38,
        edge_color=NEUTRAL_MARKS["mid"],
    )
    nx.draw_networkx_nodes(
        graph,
        pos,
        ax=ax,
        node_size=node_sizes,
        node_color=node_colors,
        edgecolors=NEUTRAL_MARKS["dark"],
        linewidths=0.8,
        alpha=0.94,
    )

    labelled_metrics = top_metrics[top_metrics["user"].isin(graph.nodes())].head(12).reset_index(drop=True)
    rank_labels = {row.user: str(index + 1) for index, row in labelled_metrics.iterrows()}
    nx.draw_networkx_labels(
        graph,
        pos,
        labels=rank_labels,
        font_size=7,
        font_weight="bold",
        font_color=TOKENS["ink"],
        ax=ax,
    )
    ax.set_axis_off()

    fig.text(0.055, 0.965, "Communication network among top active users", ha="left", va="top", fontsize=15, fontweight="semibold", color=TOKENS["ink"])
    fig.text(
        0.055,
        0.928,
        f"Top {node_count} users screened; {graph.number_of_nodes()} connected users and {len(display_edges)} strongest internal links shown. Size indicates strength; color indicates community.",
        ha="left",
        va="top",
        fontsize=9,
        color=TOKENS["muted"],
    )
    fig.text(0.78, 0.84, "Highest weighted degree", ha="left", va="top", fontsize=11, fontweight="semibold", color=TOKENS["ink"])
    fig.text(0.965, 0.84, "Strength", ha="right", va="top", fontsize=8, color=TOKENS["muted"])
    for index, row in labelled_metrics.iterrows():
        y = 0.795 - index * 0.048
        short_name = str(row["user"]).replace("@enron.com", "")
        fig.text(0.78, y, f"{index + 1:>2}.  {short_name}", ha="left", va="center", fontsize=8.5, color=TOKENS["ink"])
        fig.text(0.965, y, f"{float(row['weighted_degree']):,.0f}", ha="right", va="center", fontsize=8.5, color=TOKENS["muted"])

    save_figure(fig, path)
    return True


def generate_figures(
    clean: pd.DataFrame,
    edges: pd.DataFrame,
    stats: dict,
    user_features: pd.DataFrame,
    network_metrics: pd.DataFrame,
    edge_weights: pd.DataFrame,
    risk_users: pd.DataFrame,
    risk_keyword_stats: pd.DataFrame,
    figures_dir: Path,
    network_plot_nodes: int,
) -> dict[str, str]:
    use_chart_theme()
    figures_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, str] = {}

    monthly = stats["monthly"].copy()
    if not monthly.empty:
        monthly["month_dt"] = pd.to_datetime(monthly["month"] + "-01", errors="coerce")
        fig, ax = plt.subplots(figsize=(10, 5))
        sns.lineplot(data=monthly, x="month_dt", y="email_count", marker="o", color=COLOR_FAMILIES["blue"]["base"], ax=ax)
        ax.set_xlabel("Month")
        ax.set_ylabel("Email count")
        format_date_axis(ax)
        add_chart_header(fig, ax, "Monthly email volume", "Monthly count of cleaned Enron emails after date and duplicate filters.")
        path = figures_dir / "monthly_email_trend.png"
        save_figure(fig, path)
        paths["monthly_email_trend"] = str(path)

    for key, df, label_col, value_col, title, file_name, family_name in [
        ("top_sent_users", stats["top_sent"], "from", "sent_count", "Top 20 senders", "top20_senders.png", "orange"),
        ("top_received_users", stats["top_received"], "recipient", "received_count", "Top 20 recipients", "top20_recipients.png", "olive"),
    ]:
        if not df.empty:
            plot_df = df.sort_values(value_col, ascending=True)
            fig, ax = plt.subplots(figsize=(10, 6))
            family = COLOR_FAMILIES[family_name]
            sns.barplot(
                data=plot_df,
                x=value_col,
                y=label_col,
                color=family["base"],
                edgecolor=family["dark"],
                linewidth=1.0,
                ax=ax,
            )
            annotate_horizontal_bars(ax, plot_df[value_col])
            ax.set_xlabel("Email count")
            ax.set_ylabel("User")
            add_chart_header(fig, ax, title, "Users are ranked by cleaned message counts in the available data.")
            path = figures_dir / file_name
            save_figure(fig, path)
            paths[key] = str(path)

    work_time = stats["work_time"]
    if not work_time.empty:
        fig, ax = plt.subplots(figsize=(8, 5))
        colors = [COLOR_FAMILIES["blue"]["base"], COLOR_FAMILIES["orange"]["base"]]
        edge_colors = [COLOR_FAMILIES["blue"]["dark"], COLOR_FAMILIES["orange"]["dark"]]
        bars = ax.bar(work_time["time_type"], work_time["email_count"], color=colors, edgecolor=edge_colors, linewidth=1.0)
        ax.bar_label(bars, labels=[f"{v:,.0f}" for v in work_time["email_count"]], padding=3, fontsize=8)
        ax.set_xlabel("")
        ax.set_ylabel("Email count")
        add_chart_header(fig, ax, "Working time vs off-hours", "Working time is Monday-Friday, 09:00-18:00 in the configured timezone.")
        path = figures_dir / "worktime_vs_offhour.png"
        save_figure(fig, path)
        paths["worktime_vs_offhour"] = str(path)

    day_type = stats["day_type"]
    if not day_type.empty:
        fig, ax = plt.subplots(figsize=(8, 5))
        colors = [COLOR_FAMILIES["blue"]["base"], COLOR_FAMILIES["pink"]["base"]]
        edge_colors = [COLOR_FAMILIES["blue"]["dark"], COLOR_FAMILIES["pink"]["dark"]]
        bars = ax.bar(day_type["day_type"], day_type["email_count"], color=colors, edgecolor=edge_colors, linewidth=1.0)
        ax.bar_label(bars, labels=[f"{v:,.0f}" for v in day_type["email_count"]], padding=3, fontsize=8)
        ax.set_xlabel("")
        ax.set_ylabel("Email count")
        add_chart_header(fig, ax, "Weekday vs weekend email volume", "Weekend activity is a descriptive signal and should not be interpreted as misconduct by itself.")
        path = figures_dir / "weekday_vs_weekend.png"
        save_figure(fig, path)
        paths["weekday_vs_weekend"] = str(path)

    path = figures_dir / "top20_anomaly_scores.png"
    if generate_anomaly_score_figure(risk_users, path):
        paths["top20_anomaly_scores"] = str(path)

    if not risk_keyword_stats.empty:
        plot_df = risk_keyword_stats.sort_values("occurrence_count", ascending=False).head(20).sort_values(
            "occurrence_count", ascending=True
        )
        fig, ax = plt.subplots(figsize=(10, 6))
        family = COLOR_FAMILIES["pink"]
        sns.barplot(
            data=plot_df,
            x="occurrence_count",
            y="keyword",
            color=family["base"],
            edgecolor=family["dark"],
            linewidth=1.0,
            ax=ax,
        )
        annotate_horizontal_bars(ax, plot_df["occurrence_count"])
        ax.set_xlabel("Occurrences")
        ax.set_ylabel("Risk keyword")
        add_chart_header(fig, ax, "Risk keyword frequency", "Counts are based on simple keyword matching in subject and body text.")
        path = figures_dir / "risk_keyword_frequency.png"
        save_figure(fig, path)
        paths["risk_keyword_frequency"] = str(path)

    path = figures_dir / "communication_network_top100.png"
    if generate_communication_network_figure(network_metrics, edge_weights, path, network_plot_nodes):
        paths["communication_network_top100"] = str(path)

    corr_cols = [
        "sent_count",
        "received_count",
        "total_contacts",
        "active_days",
        "avg_daily_sent",
        "weekend_ratio",
        "offhour_ratio",
        "unique_recipients",
        "subject_avg_len",
        "body_avg_len",
        "risk_keyword_count",
        "degree",
        "weighted_degree",
        "betweenness_centrality",
        "closeness_centrality",
        "pagerank",
    ]
    corr_df = user_features.merge(network_metrics, on="user", how="left") if not user_features.empty else pd.DataFrame()
    corr_cols = [c for c in corr_cols if c in corr_df.columns]
    if len(corr_df) >= 3 and len(corr_cols) >= 2:
        corr = corr_df[corr_cols].replace([np.inf, -np.inf], np.nan).fillna(0.0).corr()
        fig, ax = plt.subplots(figsize=(12, 10))
        cmap = sns.blend_palette(
            [COLOR_FAMILIES["orange"]["base"], TOKENS["panel"], COLOR_FAMILIES["blue"]["base"]], as_cmap=True
        )
        sns.heatmap(corr, cmap=cmap, center=0, vmin=-1, vmax=1, linewidths=0.6, linecolor=TOKENS["panel"], ax=ax)
        ax.set_xlabel("")
        ax.set_ylabel("")
        add_chart_header(fig, ax, "User feature correlation heatmap", "Correlations help identify overlapping behavioral and network signals.")
        path = figures_dir / "user_feature_correlation_heatmap.png"
        save_figure(fig, path)
        paths["user_feature_correlation_heatmap"] = str(path)

    return paths


def save_csv(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, encoding="utf-8-sig")


def markdown_table(df: pd.DataFrame, columns: list[str], max_rows: int = 10) -> str:
    if df.empty:
        return "暂无可用数据。"
    view = df.loc[:, [c for c in columns if c in df.columns]].head(max_rows).copy()
    if view.empty:
        return "暂无可用数据。"

    def fmt(value):
        if isinstance(value, (float, np.floating)):
            if abs(value) >= 1000:
                return f"{value:,.0f}"
            return f"{value:.4f}".rstrip("0").rstrip(".")
        if isinstance(value, (int, np.integer)):
            return f"{value:,}"
        text = str(value)
        return text.replace("\n", " ").replace("|", "/")[:120]

    headers = list(view.columns)
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    for _, row in view.iterrows():
        lines.append("| " + " | ".join(fmt(row[col]) for col in headers) + " |")
    return "\n".join(lines)


def generate_report(
    output_dir: Path,
    input_metadata: dict,
    clean_metadata: dict,
    network_meta: dict,
    text_meta: dict,
    stats: dict,
    user_features: pd.DataFrame,
    network_metrics: pd.DataFrame,
    risk_users: pd.DataFrame,
    top_keywords: pd.DataFrame,
    risk_keyword_stats: pd.DataFrame,
) -> str:
    total_emails = stats["total_emails"]
    total_users = stats["total_users"]
    total_edges = stats["total_edges"]
    source_type = input_metadata.get("source_type", "unknown")
    input_path = input_metadata.get("input_path", "")
    source_type_display = str(source_type)
    if clean_metadata.get("resume_from_outputs"):
        source_type_display = (
            f"{source_type}（本次从已有 clean_emails.csv 和 email_edges.csv 恢复生成后续输出；原始输入路径仍见上方）"
        )

    top_risk = risk_users.head(20).copy()
    top_core = network_metrics.sort_values(["pagerank", "weighted_degree"], ascending=False).head(10)
    top_bridge = network_metrics.sort_values("betweenness_centrality", ascending=False).head(10)

    watched_users_text = []
    for _, row in top_risk.head(5).iterrows():
        reason = row.get("stat_rule_reasons", "")
        if not reason:
            reason = "Isolation Forest 综合特征分数较高"
        watched_users_text.append(f"- `{row['user']}`：{reason}；综合异常分数 {row.get('risk_score', 0):.3f}。")
    if not watched_users_text:
        watched_users_text.append("- 暂无足够数据生成用户级异常排序。")

    tfidf_note = ""
    if text_meta.get("keyword_sampled") or text_meta.get("tfidf_sampled"):
        tfidf_note = f"为控制内存使用，高频词与 TF-IDF 对 {text_meta.get('keyword_docs', text_meta.get('tfidf_docs', 0)):,} 封非空文本邮件进行固定随机抽样；风险关键词统计仍按清洗数据逐条匹配。"
    else:
        tfidf_note = f"高频词与 TF-IDF 使用 {text_meta.get('tfidf_docs', 0):,} 封非空文本邮件。"

    centrality_note = (
        "网络中心性在完整网络上计算。"
        if network_meta.get("centrality_scope") == "full_graph"
        else f"为避免大规模图计算过慢，betweenness/closeness 在 weighted_degree 最高的 {network_meta.get('centrality_limit')} 个节点子图上计算，其余节点记为 0。"
    )
    if clean_metadata.get("resume_from_outputs"):
        cleaning_stats_block = f"""- 本次为恢复运行，后续产物从已有 `clean_emails.csv` 和 `email_edges.csv` 继续生成，未重新解析原始 ZIP/TAR。
- 当前清洗后记录数：{clean_metadata.get('clean_rows', 0):,}
- 详细删除分项以首次完整解析时的日志和中间结果为准；恢复运行不会重复计算这些删除分项。"""
    else:
        cleaning_stats_block = f"""- 原始记录数：{clean_metadata.get('raw_rows', 0):,}
- 缺失发件人删除：{clean_metadata.get('missing_sender_rows_removed', 0):,}
- 无效日期删除：{clean_metadata.get('invalid_date_rows', 0):,}
- 异常日期范围删除：{clean_metadata.get('out_of_range_date_rows', 0):,}
- 重复邮件删除：{clean_metadata.get('duplicate_rows_removed', 0):,}"""

    report = f"""# 基于 Enron 邮件数据的企业内部风险与异常行为分析

## 摘要

本项目围绕 Enron 邮件通信数据构建了一套企业内部风险与异常行为分析流程，覆盖数据清洗、通信边构建、用户行为画像、通信网络分析、文本关键词分析和异常检测。清洗后共得到 **{total_emails:,}** 封邮件、**{total_users:,}** 个用户节点和 **{total_edges:,}** 条通信边。

需要强调的是，本报告中的“异常用户”或“风险线索”仅表示数据层面值得进一步关注的现象，例如邮件量显著偏高、非工作时间活跃、网络中心性较高或风险关键词较多。它不代表真实违规、欺诈或内部威胁结论。

## 数据说明

- 输入路径：`{input_path}`
- 自动识别的数据类型：`{source_type_display}`
- 清洗后邮件数：{total_emails:,}
- 用户数：{total_users:,}
- 通信边数：{total_edges:,}

本程序支持多类输入：CSV/XLSX 表格、maildir 原始邮件目录、TAR 邮件归档，以及包含表格、maildir 或 TAR 的 ZIP 压缩包。字段名不一致时，程序会将常见字段名自动映射到 `from`、`to`、`cc`、`bcc`、`date`、`subject`、`body`、`folder`、`message_id`。如果表格中存在 Kaggle Enron 常见的原始 `message` 字段，程序会进一步解析邮件头和正文。

## 数据清洗过程

1. 统一字段名并补齐缺失字段。
2. 从发件人、收件人、抄送和密送字段中提取邮箱地址，多个收件人用分号标准化。
3. 解析日期并过滤无法解析或超出设定范围的日期。
4. 删除缺失发件人的记录。
5. 优先按 `message_id` 去重；缺失 `message_id` 时按发件人、收件人、日期、主题和正文组合去重。
6. 将一封邮件的多个收件人拆分为多条通信边。

清洗统计：

{cleaning_stats_block}

## 分析问题设计

本项目关注四类问题：

1. 哪些用户在邮件通信中最活跃？
2. 邮件活动是否集中在某些月份、周末或非工作时间？
3. 哪些用户在通信网络中处于核心或桥接位置？
4. 哪些用户在行为特征、网络特征和风险关键词上呈现叠加异常线索？

## 方法设计

- 基础统计：统计发件、收件、月度趋势、工作日/周末和工作时间/非工作时间邮件量。
- 用户画像：为每个用户构建发件量、收件量、联系人数量、活跃天数、非工作时间比例、文本长度和风险关键词等特征。
- 网络分析：使用 NetworkX 构建有向加权邮件网络，边权重为通信次数。{centrality_note}
- 异常检测：结合统计规则和 Isolation Forest。统计规则用于标记单项显著偏高的指标；Isolation Forest 用于从多维特征中识别整体异常模式。
- 文本分析：统计高频词、风险关键词频率和 TF-IDF 重要词。{tfidf_note}

## 基础统计分析结果

![每月邮件数量趋势](figures/monthly_email_trend.png)

![发件数量 Top 20 用户](figures/top20_senders.png)

![收件数量 Top 20 用户](figures/top20_recipients.png)

![工作时间与非工作时间邮件数量对比](figures/worktime_vs_offhour.png)

![周末与工作日邮件数量对比](figures/weekday_vs_weekend.png)

发件数量 Top 10：

{markdown_table(stats['top_sent'], ['from', 'sent_count'], max_rows=10)}

收件数量 Top 10：

{markdown_table(stats['top_received'], ['recipient', 'received_count'], max_rows=10)}

## 通信网络分析结果

![通信网络图](figures/communication_network_top100.png)

核心用户可从 weighted_degree 和 PageRank 观察，桥接用户可从 betweenness centrality 观察。核心用户通常代表通信规模大或处在网络重要位置的人；桥接用户可能连接不同通信群体，适合进一步结合岗位、部门和时间线审查。

核心用户 Top 10：

{markdown_table(top_core, ['user', 'weighted_degree', 'degree', 'pagerank'], max_rows=10)}

桥接用户 Top 10：

{markdown_table(top_bridge, ['user', 'betweenness_centrality', 'weighted_degree', 'degree'], max_rows=10)}

## 文本分析结果

![风险关键词词频图](figures/risk_keyword_frequency.png)

风险关键词统计 Top 10：

{markdown_table(risk_keyword_stats, ['keyword', 'occurrence_count', 'email_count', 'user_count'], max_rows=10)}

高频词与 TF-IDF 关键词 Top 20：

{markdown_table(top_keywords, ['keyword', 'count', 'tfidf_score'], max_rows=20)}

文本分析使用简单英文分词、停用词过滤和关键词匹配。风险关键词包括 legal、lawsuit、investigation、fraud、confidential、secret、delete、audit、SEC 等。关键词出现只能说明相关语义值得检查，不能单独说明存在违规行为。

## 异常用户识别结果

![用户异常分数 Top 20](figures/top20_anomaly_scores.png)

![用户特征相关性热力图](figures/user_feature_correlation_heatmap.png)

异常用户 Top 20：

{markdown_table(top_risk, ['user', 'risk_score', 'anomaly_score', 'is_anomaly', 'stat_rule_count', 'stat_rule_reasons'], max_rows=20)}

## 风险线索解释

以下用户在本次数据分析中值得进一步关注，但这不是违规判断：

{chr(10).join(watched_users_text)}

建议后续结合真实组织信息进一步判断这些线索是否合理，例如岗位职责、项目周期、是否负责跨部门协调、是否处于诉讼或审计相关岗位、是否存在公开事件时间线等。单纯的邮件量高或中心性高，可能只是岗位职责导致。

## 局限性

1. 本数据集没有真实内部威胁标签，因此不能用准确率、召回率等监督学习指标评价模型效果。
2. Enron 邮件数据可能存在缺失、重复、历史备份偏差和邮件夹结构差异。
3. 工作时间按周一至周五 9:00-18:00 定义，未必符合每个员工的真实工作制度。
4. 风险关键词采用简单匹配，可能存在误报和漏报；例如法律、审计、SEC 等词可能出现在正常业务沟通中。
5. 网络中心性是结构性指标，不代表动机或行为性质。
6. Isolation Forest 是无监督异常检测，只能识别相对少见的行为模式，不能证明异常原因。

## 总结与建议

本项目形成了一套可复现的邮件风险线索挖掘流程：先清洗邮件并拆分通信边，再构建用户画像、网络指标和文本指标，最后通过统计规则与 Isolation Forest 综合识别值得进一步关注的用户。建议在正式研判时遵循“数据线索 + 业务背景 + 人工复核”的原则，避免仅凭模型分数做结论。

后续可扩展方向包括：引入部门和职位信息、按重大事件时间线分段分析、使用主题模型或句向量提升文本理解能力、比较不同邮件文件夹的行为差异，以及加入真实标签后再进行监督学习评估。
"""
    path = output_dir / "analysis_report.md"
    path.write_text(report, encoding="utf-8")
    return report


def optional_kmeans_topics(clean: pd.DataFrame, output_dir: Path, topic_count: int, max_docs: int) -> None:
    if clean.empty:
        return
    texts = (clean["subject"].fillna("") + " " + clean["body"].fillna("")).astype(str)
    nonempty = texts[texts.str.strip().ne("")]
    if len(nonempty) < topic_count * 2:
        return
    from sklearn.cluster import KMeans

    if max_docs and len(nonempty) > max_docs:
        sample = nonempty.sample(max_docs, random_state=42)
    else:
        sample = nonempty
    vectorizer = TfidfVectorizer(
        stop_words=list(CUSTOM_STOP_WORDS),
        max_features=2000,
        min_df=3 if len(sample) >= 100 else 1,
        max_df=0.9,
        token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z]{2,}\b",
    )
    matrix = vectorizer.fit_transform(sample)
    kmeans = KMeans(n_clusters=topic_count, random_state=42, n_init=10)
    labels = kmeans.fit_predict(matrix)
    terms = vectorizer.get_feature_names_out()
    rows = []
    for topic_id in range(topic_count):
        center = kmeans.cluster_centers_[topic_id]
        top_terms = [terms[i] for i in np.argsort(center)[::-1][:12]]
        rows.append(
            {
                "topic_id": topic_id,
                "sample_email_count": int((labels == topic_id).sum()),
                "top_terms": ", ".join(top_terms),
            }
        )
    save_csv(pd.DataFrame(rows), output_dir / "email_topics.csv")


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Enron email internal risk and anomaly analysis.")
    parser.add_argument(
        "--input_path",
        required=True,
        help="Path to CSV/XLSX file, maildir folder, TAR/ZIP archive, or data directory.",
    )
    parser.add_argument("--output_dir", default="./outputs", help="Directory for generated CSV, figures, and Markdown report.")
    parser.add_argument("--timezone", default="UTC", help="Timezone used for work-hour analysis, e.g. UTC or America/Chicago.")
    parser.add_argument("--min_date", default="1998-01-01", help="Minimum valid email date, inclusive. Empty string disables lower bound.")
    parser.add_argument("--max_date", default="2004-12-31", help="Maximum valid email date, inclusive. Empty string disables upper bound.")
    parser.add_argument("--contamination", type=float, default=0.03, help="IsolationForest anomaly ratio. Default: 0.03.")
    parser.add_argument("--centrality_limit", type=int, default=2500, help="Max nodes for betweenness/closeness centrality subgraph.")
    parser.add_argument("--network_plot_nodes", type=int, default=100, help="Number of active users to show in network plot.")
    parser.add_argument("--max_tfidf_docs", type=int, default=200000, help="Max non-empty emails used for TF-IDF fitting.")
    parser.add_argument("--max_emails", type=int, default=None, help="Optional cap for raw email parsing, useful for testing.")
    parser.add_argument(
        "--resume_from_outputs",
        action="store_true",
        help="Continue from existing clean_emails.csv and email_edges.csv in output_dir instead of parsing raw input again.",
    )
    parser.add_argument("--run_kmeans", action="store_true", help="Optionally run KMeans topic clustering and output email_topics.csv.")
    parser.add_argument("--topic_count", type=int, default=8, help="Number of KMeans text clusters when --run_kmeans is enabled.")
    return parser


def main() -> None:
    args = build_argument_parser().parse_args()
    input_path = Path(args.input_path).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    figures_dir = output_dir / "figures"
    output_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    clean_output_cols = ["from", "to", "cc", "bcc", "date", "subject", "body", "folder", "message_id"]
    resumed_from_outputs = bool(args.resume_from_outputs)

    if resumed_from_outputs:
        clean_path = output_dir / "clean_emails.csv"
        edges_path = output_dir / "email_edges.csv"
        if not clean_path.exists() or not edges_path.exists():
            raise FileNotFoundError(
                "--resume_from_outputs requires existing clean_emails.csv and email_edges.csv in output_dir."
            )
        log(f"Resuming from existing outputs in {output_dir}")
        log("Reading clean_emails.csv")
        clean = pd.read_csv(clean_path, dtype=str, keep_default_na=False)
        for field in clean_output_cols:
            if field not in clean.columns:
                clean[field] = ""
        clean = add_derived_columns(clean[clean_output_cols], compute_risk_counts=False)
        log(f"Resumed clean email rows: {len(clean):,}")
        log("Reading email_edges.csv")
        edges = pd.read_csv(edges_path, dtype=str, keep_default_na=False)
        log(f"Resumed communication edges: {len(edges):,}")
        input_metadata = {"source_type": "resumed_outputs", "input_path": str(input_path)}
        clean_metadata = {
            "raw_rows": int(len(clean)),
            "clean_rows": int(len(clean)),
            "missing_sender_rows_removed": 0,
            "invalid_date_rows": 0,
            "out_of_range_date_rows": 0,
            "duplicate_rows_removed": 0,
            "resume_from_outputs": True,
        }
    else:
        log(f"Loading input data from {input_path}")
        raw, input_metadata = load_input_data(input_path, max_emails=args.max_emails)
        log(f"Loaded {len(raw):,} raw records")

        log("Cleaning email fields and dates")
        clean, clean_metadata = clean_email_dataframe(raw, args)
        log(f"Clean email rows: {len(clean):,}")

        log("Building communication edge table")
        edges = build_email_edges(clean)
        log(f"Communication edges: {len(edges):,}")

        save_csv(clean[clean_output_cols], output_dir / "clean_emails.csv")
        save_csv(edges, output_dir / "email_edges.csv")

    log("Computing basic statistics and user features")
    stats = compute_basic_stats(clean, edges)
    user_features_path = output_dir / "user_features.csv"
    if resumed_from_outputs and user_features_path.exists():
        log("Reading existing user_features.csv")
        user_features = pd.read_csv(user_features_path)
    else:
        if "_risk_keyword_count" not in clean.columns or clean["_risk_keyword_count"].eq(0).all():
            clean["_risk_keyword_count"] = (
                clean["subject"].fillna("").astype(str) + " " + clean["body"].fillna("").astype(str)
            ).map(lambda text: len(RISK_RE.findall(text)))
        user_features = build_user_features(clean, edges)
        save_csv(user_features, user_features_path)

    log("Computing communication network metrics")
    network_metrics_path = output_dir / "network_metrics.csv"
    if resumed_from_outputs and network_metrics_path.exists():
        log("Reading existing network_metrics.csv")
        network_metrics = pd.read_csv(network_metrics_path)
        edge_weights = edges.groupby(["sender", "recipient"]).size().reset_index(name="weight") if not edges.empty else pd.DataFrame(
            columns=["sender", "recipient", "weight"]
        )
        network_meta = {
            "nodes": int(len(network_metrics)),
            "edges": int(len(edge_weights)),
            "centrality_limit": int(args.centrality_limit),
            "centrality_scope": "resumed_existing_metrics",
        }
    else:
        network_metrics, edge_weights, network_meta = build_network_metrics(
            edges, user_features["user"].tolist(), centrality_limit=args.centrality_limit
        )
        save_csv(network_metrics, network_metrics_path)

    log("Running statistical rules and Isolation Forest")
    risk_users_path = output_dir / "risk_users.csv"
    if resumed_from_outputs and risk_users_path.exists():
        log("Reading existing risk_users.csv")
        risk_users = pd.read_csv(risk_users_path)
    else:
        risk_users = build_risk_users(user_features, network_metrics, contamination=args.contamination)
        save_csv(risk_users, risk_users_path)

    log("Running text keyword analysis")
    top_keywords_path = output_dir / "top_keywords.csv"
    risk_keyword_stats_path = output_dir / "risk_keywords_stats.csv"
    if resumed_from_outputs and top_keywords_path.exists() and risk_keyword_stats_path.exists():
        log("Reading existing keyword outputs")
        top_keywords = pd.read_csv(top_keywords_path)
        risk_keyword_stats = pd.read_csv(risk_keyword_stats_path)
        text_meta = {"keyword_sampled": None, "keyword_docs": None, "tfidf_sampled": None, "tfidf_docs": None}
    else:
        top_keywords, risk_keyword_stats, text_meta = build_text_outputs(clean, max_tfidf_docs=args.max_tfidf_docs)
        save_csv(top_keywords, top_keywords_path)
        save_csv(risk_keyword_stats, risk_keyword_stats_path)

    if args.run_kmeans:
        log("Running optional KMeans text clustering")
        optional_kmeans_topics(clean, output_dir, topic_count=args.topic_count, max_docs=args.max_tfidf_docs)

    log("Generating figures")
    generate_figures(
        clean=clean,
        edges=edges,
        stats=stats,
        user_features=user_features,
        network_metrics=network_metrics,
        edge_weights=edge_weights,
        risk_users=risk_users,
        risk_keyword_stats=risk_keyword_stats,
        figures_dir=figures_dir,
        network_plot_nodes=args.network_plot_nodes,
    )

    log("Writing Markdown report")
    run_metadata = {
        "input": input_metadata,
        "cleaning": clean_metadata,
        "network": network_meta,
        "text": text_meta,
        "outputs": {
            "clean_emails": str(output_dir / "clean_emails.csv"),
            "email_edges": str(output_dir / "email_edges.csv"),
            "user_features": str(output_dir / "user_features.csv"),
            "network_metrics": str(output_dir / "network_metrics.csv"),
            "risk_users": str(output_dir / "risk_users.csv"),
            "top_keywords": str(output_dir / "top_keywords.csv"),
            "risk_keywords_stats": str(output_dir / "risk_keywords_stats.csv"),
            "analysis_report": str(output_dir / "analysis_report.md"),
        },
    }
    input_metadata["input_path"] = str(input_path)
    generate_report(
        output_dir=output_dir,
        input_metadata=input_metadata,
        clean_metadata=clean_metadata,
        network_meta=network_meta,
        text_meta=text_meta,
        stats=stats,
        user_features=user_features,
        network_metrics=network_metrics,
        risk_users=risk_users,
        top_keywords=top_keywords,
        risk_keyword_stats=risk_keyword_stats,
    )
    (output_dir / "run_metadata.json").write_text(json.dumps(run_metadata, ensure_ascii=False, indent=2), encoding="utf-8")

    log(f"Done. Outputs written to {output_dir}")


if __name__ == "__main__":
    main()
