"""Exact JSON representation of the bytes sent to the target."""

import base64
from typing import Dict


def encode_payload_record(payload: bytes) -> Dict[str, object]:
    """Describe bytes redundantly, so that any alteration can be noticed."""
    return {
        "encoding": "base64",
        "data": base64.b64encode(payload).decode("ascii"),
        "hex": payload.hex(),
        "length_bytes": len(payload),
    }


def decode_payload_record(record: Dict[str, object]) -> bytes:
    """Return the recorded bytes, or raise ValueError if the copies disagree."""
    if not isinstance(record, dict) or not isinstance(record.get("data"), str):
        raise ValueError("The report contains no Base64 payload.")
    payload = base64.b64decode(record["data"], validate=True)
    if record != encode_payload_record(payload):
        raise ValueError(
            "The Base64, hexadecimal and length of the payload do not agree."
        )
    return payload
