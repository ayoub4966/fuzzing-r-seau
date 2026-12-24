"""Mutation generation, reward association, and optional network orchestration."""

import math
import random
import time
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple, TYPE_CHECKING

from .bandit import EpsilonGreedyBandit
from .defect_registry import DefectRegistry
from .detection import AnomalyDetector, DetectionResult
from .mutation_strategies import (
    DEFAULT_FIELD_LENGTH_LIMIT,
    MutationStrategy,
    build_login_payload,
    default_strategies,
)
from .network_client import NetworkClient, NetworkExchange
from .reward_interface import RewardEvaluator

if TYPE_CHECKING:
    from .reporting import AIReportWriter


STOP_COMPLETED = "completed"
STOP_UNAVAILABLE = "target_unavailable"
STOP_INDETERMINATE = "target_state_indeterminate"
STOP_INTERRUPTED = "interrupted"
STOP_ERROR = "error"

# A target is given up only after this many rounds of control probes. The delay
# leaves a slow target a chance to recover between two rounds.
DEFAULT_RECOVERY_ATTEMPTS = 3
DEFAULT_RECOVERY_DELAY = 2.0


@dataclass(frozen=True)
class MutationCase:
    """Immutable identity and payload for one AI-selected test case."""

    case_id: str
    test_case_number: int
    strategy_name: str
    payload: bytes
    generated_at_utc: str


@dataclass(frozen=True)
class CampaignRecord:
    """Completed test case; its reward is None when nothing was learned."""

    case: MutationCase
    execution: NetworkExchange
    detection: DetectionResult
    reward: Optional[float]
    report_path: Path
    elapsed_seconds: float = 0.0


@dataclass(frozen=True)
class CampaignSummary:
    """Facts about one campaign, available even when it stopped early."""

    started_at_utc: str
    elapsed_seconds: float
    requested_cases: int
    stop_reason: str
    records: Tuple[CampaignRecord, ...]
    epsilon: float
    max_field_length: int
    known_signatures_at_start: int = 0
    known_exact_cases_at_start: int = 0


class AIEngine:
    """Generate mutations offline or orchestrate an injected TCP campaign.

    Rewards are never inferred here from CRASH, HANG, TIMEOUT, or any other
    detector label. A network campaign requires a caller-supplied evaluator.
    """

    def __init__(
        self,
        bandit: Optional[EpsilonGreedyBandit] = None,
        strategies: Optional[Dict[str, MutationStrategy]] = None,
        username: str = "ayoub",
        password: str = "1234",
        max_field_length: int = DEFAULT_FIELD_LENGTH_LIMIT,
        statistics_path: Optional[Path] = None,
        rng: Optional[random.Random] = None,
    ) -> None:
        self.strategies = strategies if strategies is not None else default_strategies()
        if not self.strategies:
            raise ValueError("At least one mutation strategy is required.")
        if not isinstance(username, str) or not isinstance(password, str):
            raise TypeError("LOGIN seed fields must be strings.")
        if (
            isinstance(max_field_length, bool)
            or not isinstance(max_field_length, int)
            or not 1 <= max_field_length <= 4096
        ):
            raise ValueError("max_field_length must be between 1 and 4096.")

        self.bandit = bandit or EpsilonGreedyBandit(self.strategies.keys())
        if set(self.bandit.arms) != set(self.strategies):
            raise ValueError("Bandit arms must match the configured strategies.")

        self.username = username
        self.password = password
        self.max_field_length = max_field_length
        self.statistics_path = (
            None if statistics_path is None else Path(statistics_path)
        )
        self._rng = rng if rng is not None else random.Random()
        self._next_test_case_number = 1
        self._pending_cases: Dict[str, MutationCase] = {}
        self.last_campaign: Optional[CampaignSummary] = None

    def next_case(self) -> MutationCase:
        """Select a strategy and generate an immutable, reward-trackable case."""
        strategy_name = self.bandit.select_arm()
        strategy = self.strategies[strategy_name]
        try:
            payload = strategy.mutate(
                self.username,
                self.password,
                self._rng,
                self.max_field_length,
            )
            if not isinstance(payload, bytes):
                raise TypeError(
                    "Strategy {!r} must return a bytes payload.".format(
                        strategy_name
                    )
                )
        except BaseException:
            self.bandit.cancel_selection(strategy_name)
            raise

        case = MutationCase(
            case_id=uuid.uuid4().hex,
            test_case_number=self._next_test_case_number,
            strategy_name=strategy_name,
            payload=payload,
            generated_at_utc=datetime.now(timezone.utc).isoformat(),
        )
        self._next_test_case_number += 1
        self._pending_cases[case.case_id] = case
        return case

    def submit_reward(self, case_id: str, reward: float) -> None:
        """Apply a reward only to the strategy that created the identified case."""
        self._close_case(case_id, reward)

    def discard_case(self, case_id: str) -> None:
        """Close an executed case whose result is too unreliable to learn from."""
        self._close_case(case_id, None)

    def cancel_case(self, case_id: str) -> None:
        """Forget a case that could not be completed, as if never selected."""
        case = self._pending_cases.pop(case_id, None)
        if case is not None:
            self.bandit.cancel_selection(case.strategy_name)

    def cancel_pending_cases(self) -> None:
        """Forget every generated case that was never executed."""
        for case_id in list(self._pending_cases):
            self.cancel_case(case_id)

    def _close_case(self, case_id: str, reward: Optional[float]) -> None:
        """Close a case once; undo the update if statistics cannot be saved."""
        if case_id not in self._pending_cases:
            raise KeyError("Unknown or already evaluated case id: {!r}".format(case_id))

        strategy_name = self._pending_cases[case_id].strategy_name
        previous_state = self.bandit.snapshot()
        try:
            if reward is None:
                self.bandit.discard_observation(strategy_name)
            else:
                self.bandit.update(strategy_name, reward)
            if self.statistics_path is not None:
                self.bandit.save(self.statistics_path)
        except BaseException:
            self.bandit.restore(previous_state)
            raise
        del self._pending_cases[case_id]

    def save_statistics(self, path: Optional[Path] = None) -> None:
        """Persist bandit state to the configured or explicitly supplied path."""
        destination = Path(path) if path is not None else self.statistics_path
        if destination is None:
            raise ValueError("No bandit statistics path has been configured.")
        self.bandit.save(destination)

    def run_network_campaign(
        self,
        iterations: int,
        client: NetworkClient,
        detector: AnomalyDetector,
        reporter: "AIReportWriter",
        evaluator: RewardEvaluator,
        registry: Optional[DefectRegistry] = None,
        recovery_attempts: int = DEFAULT_RECOVERY_ATTEMPTS,
        recovery_delay: float = DEFAULT_RECOVERY_DELAY,
    ) -> List[CampaignRecord]:
        """Run a network campaign with caller-defined reward semantics.

        A mutation is sent only when the target is known to answer valid LOGIN
        requests, so that a defect is never attributed to a later mutation. If
        the target stays silent, the campaign stops and ``last_campaign`` gives
        the reason. Unexpected errors propagate after the current selection has
        been cancelled; earlier reports and statistics are kept.
        """
        if isinstance(iterations, bool) or not isinstance(iterations, int):
            raise TypeError("iterations must be a positive integer.")
        if iterations <= 0:
            raise ValueError("iterations must be a positive integer.")
        if evaluator is None or not callable(getattr(evaluator, "evaluate", None)):
            raise TypeError("A RewardEvaluator is required for network campaigns.")

        if (
            isinstance(recovery_attempts, bool)
            or not isinstance(recovery_attempts, int)
            or recovery_attempts <= 0
        ):
            raise ValueError("recovery_attempts must be a positive integer.")
        if not math.isfinite(recovery_delay) or recovery_delay < 0:
            raise ValueError("recovery_delay must be a finite, non-negative number.")
        if registry is None:
            registry = DefectRegistry()

        started_at = time.monotonic()
        started_at_utc = datetime.now(timezone.utc).isoformat()
        known_signatures = len(registry)
        known_exact_cases = registry.exact_case_count
        records: List[CampaignRecord] = []
        stop_reason = STOP_ERROR
        target_verified = False
        try:
            for _ in range(iterations):
                if not target_verified:
                    state = detector.wait_until_available(
                        recovery_attempts, recovery_delay
                    )
                    if state != "available":
                        stop_reason = (
                            STOP_UNAVAILABLE
                            if state == "unavailable"
                            else STOP_INDETERMINATE
                        )
                        break
                record = self._run_case(
                    client, detector, reporter, evaluator, registry, started_at
                )
                records.append(record)
                target_verified = _target_answered(record)
            else:
                stop_reason = STOP_COMPLETED
        except KeyboardInterrupt:
            stop_reason = STOP_INTERRUPTED
            raise
        finally:
            self.last_campaign = CampaignSummary(
                started_at_utc=started_at_utc,
                elapsed_seconds=round(time.monotonic() - started_at, 6),
                requested_cases=iterations,
                stop_reason=stop_reason,
                records=tuple(records),
                epsilon=self.bandit.epsilon,
                max_field_length=self.max_field_length,
                known_signatures_at_start=known_signatures,
                known_exact_cases_at_start=known_exact_cases,
            )
        return records

    def _run_case(
        self,
        client: NetworkClient,
        detector: AnomalyDetector,
        reporter: "AIReportWriter",
        evaluator: RewardEvaluator,
        registry: DefectRegistry,
        started_at: float,
    ) -> CampaignRecord:
        """Run one complete cycle, or undo the selection if any step fails."""
        case = self.next_case()
        try:
            execution = client.exchange(case.payload)
            detection = registry.annotate(
                detector.analyze(execution),
                case.payload,
                self.username,
                self.password,
            )
            reward = (
                evaluator.evaluate(case, execution, detection)
                if detection.is_reliable
                else None
            )
            if reward is not None:
                reward = self.bandit.validate_reward(reward)
            report_path = reporter.write(
                case,
                execution,
                detection,
                client.host,
                client.port,
                reward=reward,
                timeouts={
                    "connect": client.connect_timeout,
                    "send": client.send_timeout,
                    "receive": client.receive_timeout,
                },
            )
            try:
                if reward is None:
                    self.discard_case(case.case_id)
                else:
                    self.submit_reward(case.case_id, reward)
            except BaseException:
                reporter.mark_reward_not_applied(report_path)
                raise
        except BaseException:
            self.cancel_case(case.case_id)
            raise

        registry.record(detection)
        return CampaignRecord(
            case=case,
            execution=execution,
            detection=detection,
            reward=reward,
            report_path=report_path,
            elapsed_seconds=round(time.monotonic() - started_at, 6),
        )


def _target_answered(record: CampaignRecord) -> bool:
    """Whether the last exchanges already prove that the target is available."""
    if record.execution.status == "response":
        return True
    probes = record.detection.control_probes
    return bool(probes) and all(probe.status == "response" for probe in probes)


def valid_login_seed(username: str = "ayoub", password: str = "1234") -> bytes:
    """Return the unchanged valid LOGIN request used as a mutation seed."""
    return build_login_payload(username, password)
