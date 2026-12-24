"""JSON reporting isolated from existing O3/O4 report locations."""

import json
import logging
import os
import uuid
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Optional, TYPE_CHECKING

from .detection import DEFECT_TYPES, DetectionResult
from .network_client import NetworkExchange
from .payload_record import encode_payload_record

if TYPE_CHECKING:
    from .ai_engine import CampaignSummary
    from .replay import DefectReport, ReplayResult


def _exchange_record(exchange: NetworkExchange) -> Dict[str, object]:
    return {
        "status": exchange.status,
        "connected": exchange.connected,
        "duration_seconds": exchange.duration_seconds,
        "bytes_sent": exchange.bytes_sent,
        "response": encode_payload_record(exchange.response),
        "error": exchange.error,
    }


def _write_json(path: Path, record: Dict[str, object]) -> None:
    """Write strict JSON atomically: never NaN, never a truncated file."""
    text = json.dumps(record, ensure_ascii=False, indent=2, allow_nan=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_name(path.name + ".tmp")
    try:
        temporary_path.write_text(text + "\n", encoding="utf-8", newline="\n")
        os.replace(str(temporary_path), str(path))
    finally:
        temporary_path.unlink(missing_ok=True)


def _count_status(statuses: Counter, status: str) -> Dict[str, int]:
    by_type = {name: statuses[(name, status)] for name in DEFECT_TYPES}
    return {"total": sum(by_type.values()), "by_type": by_type}


def _selection_record(epsilon: float) -> Dict[str, object]:
    """Name the selection mode without confusing it with the Boofuzz baseline."""
    return {
        "mode": "uniform_ai_strategies" if epsilon == 1 else "epsilon_greedy",
        "epsilon": epsilon,
        "is_boofuzz_baseline": False,
        "note": "Avec epsilon=1, le moteur IA tire ses propres stratégies au "
        "hasard : cela mesure l'apport de l'apprentissage et ne remplace pas la "
        "référence Boofuzz, dont les mutations, l'ordre et la détection diffèrent.",
    }


def _reproduction_record(
    detection: DetectionResult,
    host: str,
    port: int,
    timeouts: Optional[Dict[str, float]],
    filename: str,
) -> Dict[str, object]:
    """Describe how to replay a defect, or why the data does not allow it."""
    if detection.anomaly_type not in DEFECT_TYPES:
        return {"possible": False, "reason": "Aucun défaut à reproduire."}
    if not detection.attributable:
        return {
            "possible": False,
            "reason": "Le défaut n'est pas attribuable à ce message.",
        }
    if timeouts is None:
        return {"possible": False, "reason": "Les délais réseau sont inconnus."}
    return {
        "possible": True,
        "verified": False,
        "status": "not_verified",
        "steps": [
            "Démarrer le serveur cible sur {}:{}.".format(host, port),
            "Vérifier qu'il répond à la requête valide LOGIN|ayoub|1234.",
            "Envoyer une seule fois les octets exacts de payload.data (Base64).",
            "Attendre {} s au plus, puis envoyer deux requêtes LOGIN valides."
            .format(timeouts["receive"]),
            "Comparer le résultat au type attendu : {}.".format(
                detection.anomaly_type
            ),
        ],
        "command": "python -m ai.experiment --replay <dossier>/{}".format(filename),
    }


class AIReportWriter:
    """Write one unique JSON report per AI test case, and one per campaign."""

    def __init__(self, directory: Path = Path("results") / "ai-reports") -> None:
        self.directory = Path(directory)

    def write(
        self,
        case,
        exchange: NetworkExchange,
        detection: DetectionResult,
        host: str,
        port: int,
        reward: Optional[float] = None,
        timeouts: Optional[Dict[str, float]] = None,
    ) -> Path:
        """Persist case, transport, detection, and optional evaluated reward."""
        if exchange.payload != case.payload:
            raise ValueError("The execution payload does not match the mutation case.")

        observed_at = datetime.now(timezone.utc)
        filename = (
            "ai-case-{}-{}-{}-{}.json".format(
                case.test_case_number,
                case.strategy_name,
                observed_at.strftime("%Y%m%dT%H%M%S.%fZ"),
                uuid.uuid4().hex,
            )
        )
        record = {
            "schema_version": 2,
            "mode": "ai",
            "case_id": case.case_id,
            "test_case_number": case.test_case_number,
            "strategy": case.strategy_name,
            "generated_at_utc": case.generated_at_utc,
            "observed_at_utc": observed_at.isoformat(),
            "target": {"ip": host, "port": port},
            "timeouts_seconds": timeouts,
            "payload": encode_payload_record(case.payload),
            "execution": _exchange_record(exchange),
            "detection": {
                "anomaly_type": detection.anomaly_type,
                "status": detection.status,
                "description": detection.description,
                "attributable": detection.attributable,
                "signature": detection.signature,
                "fingerprint": detection.fingerprint,
                "is_new": detection.is_new,
                "novelty": detection.novelty,
                "control_probes": [
                    _exchange_record(probe) for probe in detection.control_probes
                ],
            },
            "reward": reward,
            "reward_applied": reward is not None,
            "reproduction": _reproduction_record(
                detection, host, port, timeouts, filename
            ),
        }

        report_path = self.directory / filename
        _write_json(report_path, record)
        return report_path

    @staticmethod
    def mark_reward_not_applied(report_path: Path) -> None:
        """Flag a report whose reward never reached the bandit statistics.

        The defect evidence is kept. A failure here is only logged, so that it
        does not hide the error that prevented the update.
        """
        try:
            record = json.loads(Path(report_path).read_text(encoding="utf-8"))
            record["reward_applied"] = False
            _write_json(Path(report_path), record)
        except (OSError, ValueError):
            logging.getLogger(__name__).exception(
                "Impossible de corriger le rapport IA %s.", report_path
            )

    def write_summary(
        self,
        summary: "CampaignSummary",
        host: str,
        port: int,
        conditions: Optional[Dict[str, object]] = None,
    ) -> Path:
        """Persist the figures needed to plot defects over time.

        Two campaigns are comparable only under equivalent conditions, which is
        why the conditions are stored next to the results.
        """
        defects = [
            record for record in summary.records if record.detection.signature
        ]
        counts = Counter(record.detection.anomaly_type for record in defects)
        statuses = Counter(
            (record.detection.anomaly_type, record.detection.status)
            for record in defects
        )
        novelties = Counter(record.detection.novelty for record in defects)
        started_at = datetime.fromisoformat(summary.started_at_utc)
        path = self.directory / "ai-campaign-{}-{}.json".format(
            started_at.strftime("%Y%m%dT%H%M%S.%fZ"), uuid.uuid4().hex
        )
        _write_json(
            path,
            {
                "schema_version": 2,
                "mode": "ai",
                "selection": _selection_record(summary.epsilon),
                "target": {"ip": host, "port": port},
                "started_at_utc": summary.started_at_utc,
                "elapsed_seconds": summary.elapsed_seconds,
                "stop_reason": summary.stop_reason,
                "requested_cases": summary.requested_cases,
                "executed_cases": len(summary.records),
                "distinct_messages": len({r.case.payload for r in summary.records}),
                "outcomes": dict(
                    Counter(r.detection.anomaly_type for r in summary.records)
                ),
                "defects": {
                    "total": len(defects),
                    "by_type": {name: counts[name] for name in DEFECT_TYPES},
                    "confirmed": _count_status(statuses, "confirmed"),
                    "suspected": _count_status(statuses, "suspected"),
                    "by_novelty": {
                        name: novelties[name]
                        for name in ("new", "similar", "exact_duplicate")
                    },
                    "distinct_exact_cases": len(
                        {record.detection.fingerprint for record in defects}
                    ),
                    "distinct_signatures": len(
                        {record.detection.signature for record in defects}
                    ),
                    "new_signatures": sum(
                        bool(record.detection.is_new) for record in defects
                    ),
                },
                "history_at_start": {
                    "known_exact_cases": summary.known_exact_cases_at_start,
                    "known_signatures": summary.known_signatures_at_start,
                },
                "timeline": [
                    {
                        "elapsed_seconds": record.elapsed_seconds,
                        "test_case_number": record.case.test_case_number,
                        "strategy": record.case.strategy_name,
                        "anomaly_type": record.detection.anomaly_type,
                        "status": record.detection.status,
                        "signature": record.detection.signature,
                        "fingerprint": record.detection.fingerprint,
                        "is_new": record.detection.is_new,
                        "novelty": record.detection.novelty,
                        "report": Path(record.report_path).name,
                    }
                    for record in defects
                ],
                "conditions": {
                    "epsilon": summary.epsilon,
                    "max_field_length": summary.max_field_length,
                    **(conditions or {}),
                },
            },
        )
        return path

    def write_replay(self, source: "DefectReport", result: "ReplayResult") -> Path:
        """Persist a replay next to, and never inside, the original report."""
        replayed_at = datetime.now(timezone.utc)
        path = self.directory / "ai-replay-{}-{}.json".format(
            replayed_at.strftime("%Y%m%dT%H%M%S.%fZ"), uuid.uuid4().hex
        )
        _write_json(
            path,
            {
                "schema_version": 1,
                "mode": "ai-replay",
                "replayed_at_utc": replayed_at.isoformat(),
                "source_report": {
                    "name": source.path.name,
                    "sha256": source.sha256,
                    "case_id": source.case_id,
                },
                "target": {"ip": source.host, "port": source.port},
                "timeouts_seconds": source.timeouts,
                "payload": encode_payload_record(source.payload),
                "fingerprint": source.fingerprint,
                "expected_anomaly_type": source.anomaly_type,
                "reproduction": {
                    "status": result.status,
                    "requested_attempts": result.requested_attempts,
                    "executed_attempts": len(result.attempts),
                    "reproduced": result.count("reproduced"),
                    "not_reproduced": result.count("not_reproduced"),
                    "inconclusive": result.count("inconclusive"),
                    "stop_reason": result.stop_reason,
                    "error": result.error,
                },
                "attempts": [
                    {
                        "outcome": attempt.outcome,
                        "execution": _exchange_record(attempt.execution),
                        "detection": {
                            "anomaly_type": attempt.detection.anomaly_type,
                            "status": attempt.detection.status,
                            "description": attempt.detection.description,
                            "attributable": attempt.detection.attributable,
                            "control_probes": [
                                _exchange_record(probe)
                                for probe in attempt.detection.control_probes
                            ],
                        },
                    }
                    for attempt in result.attempts
                ],
            },
        )
        return path
