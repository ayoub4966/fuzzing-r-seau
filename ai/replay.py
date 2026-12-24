"""Replay of one reported defect, with an honest verdict on reproducibility."""

import hashlib
import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from .defect_registry import defect_fingerprint, read_reported_case
from .detection import AnomalyDetector, DetectionResult
from .network_client import NetworkClient, NetworkExchange


NOT_VERIFIED = "not_verified"
OBSERVED = "observed"
REPEATED = "repeated"
DEFAULT_REPLAY_COUNT = 3


@dataclass(frozen=True)
class DefectReport:
    """Verified content of the report whose message is to be replayed."""

    path: Path
    sha256: str
    case_id: str
    host: str
    port: int
    timeouts: Dict[str, float]
    anomaly_type: str
    payload: bytes

    @property
    def fingerprint(self) -> str:
        return defect_fingerprint(self.anomaly_type, self.payload)


@dataclass(frozen=True)
class ReplayAttempt:
    """One replay; its outcome compares the observation with the report."""

    outcome: str
    execution: NetworkExchange
    detection: DetectionResult


@dataclass(frozen=True)
class ReplayResult:
    """Every attempt, including the inconclusive ones."""

    requested_attempts: int
    attempts: Tuple[ReplayAttempt, ...]
    stop_reason: str
    error: Optional[str] = None

    def count(self, outcome: str) -> int:
        return sum(attempt.outcome == outcome for attempt in self.attempts)

    @property
    def status(self) -> str:
        """Return the strength of the evidence collected.

        "repeated" requires at least two successes and no conclusive failure:
        one success may be a coincidence, and is only "observed".
        """
        reproduced = self.count("reproduced")
        if reproduced >= 2 and self.count("not_reproduced") == 0:
            return REPEATED
        return OBSERVED if reproduced else NOT_VERIFIED


def load_defect_report(path: Path) -> DefectReport:
    """Read and verify a report. Raise ValueError if it cannot be replayed."""
    content = Path(path).read_bytes()
    try:
        report = json.loads(content.decode("utf-8"))
        detection, payload = read_reported_case(report)
        if not detection.is_defect or not report["reproduction"]["possible"]:
            raise ValueError("The report contains no reproducible defect.")
        source = DefectReport(
            path=Path(path),
            sha256=hashlib.sha256(content).hexdigest(),
            case_id=report["case_id"],
            host=report["target"]["ip"],
            port=report["target"]["port"],
            timeouts={
                name: report["timeouts_seconds"][name]
                for name in ("connect", "send", "receive")
            },
            anomaly_type=detection.anomaly_type,
            payload=payload,
        )
    except (KeyError, TypeError, AttributeError) as error:
        raise ValueError("Malformed AI report: {!r}.".format(error)) from error
    return source


def replay_defect(
    source: DefectReport,
    client: NetworkClient,
    detector: AnomalyDetector,
    count: int,
    recovery_attempts: int,
    recovery_delay: float,
) -> ReplayResult:
    """Send the exact reported bytes up to ``count`` times.

    Each attempt starts only once the target answers valid LOGIN requests. A
    crash or a hang therefore needs a server restart between two attempts; if
    the target does not come back, the replay stops with the evidence so far.

    An interruption or an unexpected error also ends the replay instead of
    discarding the finished attempts: ``stop_reason`` and ``error`` report it.
    """
    if (client.host, client.port) != (source.host, source.port):
        raise ValueError("The client does not match the target of the report.")
    if isinstance(count, bool) or not isinstance(count, int) or count <= 0:
        raise ValueError("count must be a positive integer.")

    attempts: List[ReplayAttempt] = []
    stop_reason = "completed"
    failure = None
    execution: Optional[NetworkExchange] = None
    try:
        for _ in range(count):
            state = detector.wait_until_available(recovery_attempts, recovery_delay)
            if state != "available":
                stop_reason = (
                    "target_unavailable"
                    if state == "unavailable"
                    else "target_state_indeterminate"
                )
                break
            execution = client.exchange(source.payload)
            detection = detector.analyze(execution)
            if not detection.is_reliable:
                outcome = "inconclusive"
            elif detection.anomaly_type == source.anomaly_type:
                outcome = "reproduced"
            else:
                outcome = "not_reproduced"
            attempts.append(ReplayAttempt(outcome, execution, detection))
            execution = None
    except KeyboardInterrupt:
        stop_reason = "interrupted"
    except Exception as error:
        stop_reason = "error"
        failure = "{}: {}".format(type(error).__name__, error)
        logging.getLogger(__name__).exception("Rejeu arrêté par une erreur.")
    if execution is not None:
        # The message was exchanged, but its analysis did not finish.
        attempts.append(
            ReplayAttempt(
                "inconclusive",
                execution,
                DetectionResult(
                    "INDETERMINATE",
                    "indeterminate",
                    "L'analyse de cet essai n'a pas pu se terminer.",
                ),
            )
        )
    return ReplayResult(count, tuple(attempts), stop_reason, failure)
