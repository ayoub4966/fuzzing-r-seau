"""History of discovered defects, used to tell new ones from duplicates.

Two notions are kept apart:

* the fingerprint is an exact identity: same defect type, same bytes sent;
* the signature is an approximate group of defects that look alike.

Only a fingerprint can prove that a case is a duplicate. A shared signature is a
similarity, never an identity.
"""

import hashlib
import json
import logging
from dataclasses import replace
from pathlib import Path
from typing import Dict, List, Set, Tuple

from .detection import DEFECT_TYPES, DetectionResult
from .payload_record import decode_payload_record


NEW = "new"
SIMILAR = "similar"
EXACT_DUPLICATE = "exact_duplicate"

# Version 1 has neither attribution nor timeouts. Version 2 added both, and later
# the fingerprint. Any other version is unknown and must not be interpreted.
SUPPORTED_REPORT_VERSIONS = (1, 2)

_NAMED_BYTES = {0x00: "nul", 0x09: "tab", 0x0A: "lf", 0x0D: "cr"}


def defect_fingerprint(anomaly_type: str, payload: bytes) -> str:
    """Identify one exact case: defect type and SHA-256 of the message."""
    return "{}:{}".format(anomaly_type, hashlib.sha256(payload).hexdigest())


def read_reported_case(report: Dict[str, object]) -> Tuple[DetectionResult, bytes]:
    """Return the detection and exact message of a report, once verified.

    Raise ValueError if the version is unknown, or if the message, the defect
    type and the fingerprint contradict each other. Reports written before the
    fingerprint existed remain valid.
    """
    version = report.get("schema_version")
    if type(version) is not int or version not in SUPPORTED_REPORT_VERSIONS:
        raise ValueError("Unsupported report version: {!r}.".format(version))

    payload = decode_payload_record(report["payload"])
    recorded = report["detection"]
    if version == 1:
        # Same rule as the detector, applied to the recorded transmission.
        execution = report["execution"]
        attributable = (
            recorded["anomaly_type"] in DEFECT_TYPES
            and execution["connected"] is True
            and execution["bytes_sent"] == len(payload)
        )
    else:
        attributable = recorded.get("attributable") is True
    detection = DetectionResult(
        recorded["anomaly_type"], recorded["status"], "", attributable=attributable
    )

    if "fingerprint" in recorded or "novelty" in recorded:
        expected = (
            defect_fingerprint(detection.anomaly_type, payload)
            if detection.is_defect
            else None
        )
        if recorded.get("fingerprint") != expected:
            raise ValueError(
                "The fingerprint does not match the reported defect and message."
            )
    return detection, payload


def _length_bucket(length: int) -> str:
    """Return the power-of-two range of a length, for example 64-127.

    These ranges assume nothing about the thresholds of the server.
    """
    low = 1 << (length.bit_length() - 1)
    return "{}-{}".format(low, 2 * low - 1)


def _special_bytes(value: bytes) -> List[str]:
    """Name the kinds of bytes that are neither ASCII letters nor digits."""
    kinds = set()
    for byte in value:
        if byte in _NAMED_BYTES:
            kinds.add(_NAMED_BYTES[byte])
        elif byte >= 0x80:
            kinds.add("non_ascii")
        elif byte < 0x20 or byte == 0x7F:
            kinds.add("control")
        elif not chr(byte).isalnum():
            kinds.add("symbol")
    return sorted(kinds)


def _describe_field(value: bytes, seed: bytes) -> str:
    if not value:
        return "empty"
    special = _special_bytes(value)
    if special:
        kind = "special({})".format("+".join(special))
    elif len(value) > len(seed):
        kind = "longer"
    elif len(value) < len(seed):
        kind = "shorter"
    else:
        kind = "substituted"
    return "{}[{}]".format(kind, _length_bucket(len(value)))


def _describe_structure(payload: bytes, separators: int, username: bytes) -> str:
    if not payload.startswith(b"LOGIN"):
        return "command"
    if separators > 2:
        return "separator_doubled" if b"||" in payload else "separator_added"
    if separators < 2:
        if payload.startswith(b"LOGIN" + username):
            return "separator_missing"
        return "separator_replaced"
    return "command"


def defect_signature(
    anomaly_type: str, payload: bytes, username: str, password: str
) -> str:
    """Group defects by type, altered field, alteration and length range.

    This is an approximation in both directions: two bugs may share a group,
    and one bug may span several groups (a length bug spans several ranges).
    The root cause is not observable from the network. The mutation strategy is
    left out on purpose: different strategies can send the same message.
    """
    seeds = (username.encode("utf-8"), password.encode("utf-8"))
    parts = (payload[:-1] if payload.endswith(b"\n") else payload).split(b"|")
    if len(parts) != 3 or parts[0] != b"LOGIN":
        alteration = "structure=" + _describe_structure(
            payload, len(parts) - 1, seeds[0]
        )
    elif (parts[2], parts[1]) == seeds and seeds[0] != seeds[1]:
        alteration = "structure=field_order"
    else:
        alteration = ",".join(
            "{}={}".format(name, _describe_field(value, seed))
            for name, value, seed in zip(("username", "password"), parts[1:], seeds)
            if value != seed
        ) or "unchanged"
    return "{}:{}".format(anomaly_type, alteration)


class DefectRegistry:
    """Remember the exact cases and the groups of the defects reported so far."""

    def __init__(self) -> None:
        self._signatures: Set[str] = set()
        self._fingerprints: Set[str] = set()

    def __len__(self) -> int:
        """Return the number of known approximate groups."""
        return len(self._signatures)

    @property
    def exact_case_count(self) -> int:
        """Return the number of known exact cases."""
        return len(self._fingerprints)

    @classmethod
    def from_reports(
        cls,
        directory: Path,
        host: str,
        port: int,
        username: str = "ayoub",
        password: str = "1234",
    ) -> "DefectRegistry":
        """Rebuild the history of one target from its existing AI reports.

        Reports are the single source of truth, so no second file can disagree
        with them. Identities are recomputed from the reported bytes, so that
        old reports follow the current grouping rule. A report that is
        unreadable, altered or of an unknown version is never counted: it is
        skipped with a warning.
        """
        registry = cls()
        for path in sorted(Path(directory).glob("ai-case-*.json")):
            try:
                report = json.loads(path.read_text(encoding="utf-8"))
                detection, payload = read_reported_case(report)
                if detection.is_defect and report["target"] == {
                    "ip": host,
                    "port": port,
                }:
                    registry.record(
                        registry.annotate(detection, payload, username, password)
                    )
            except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
                logging.getLogger(__name__).warning(
                    "Rapport IA invalide ignoré : %s (%s)", path, error
                )
        return registry

    def annotate(
        self,
        detection: DetectionResult,
        payload: bytes,
        username: str,
        password: str,
    ) -> DetectionResult:
        """Add identity, group and novelty to an attributable defect."""
        if not detection.is_defect:
            return detection
        fingerprint = defect_fingerprint(detection.anomaly_type, payload)
        signature = defect_signature(
            detection.anomaly_type, payload, username, password
        )
        if fingerprint in self._fingerprints:
            novelty = EXACT_DUPLICATE
        elif signature in self._signatures:
            novelty = SIMILAR
        else:
            novelty = NEW
        return replace(
            detection,
            signature=signature,
            is_new=novelty == NEW,
            fingerprint=fingerprint,
            novelty=novelty,
        )

    def record(self, detection: DetectionResult) -> None:
        """Remember an annotated defect once its report has been written."""
        if detection.signature is not None and detection.fingerprint is not None:
            self._signatures.add(detection.signature)
            self._fingerprints.add(detection.fingerprint)
