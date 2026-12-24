"""Injection point for project-specific reward policy."""

from typing import Optional, Protocol, TYPE_CHECKING

from .detection import DetectionResult
from .network_client import NetworkExchange

if TYPE_CHECKING:
    from .ai_engine import MutationCase


class RewardEvaluator(Protocol):
    """Contract between the engine and a reward policy.

    The interface itself assigns no values; see ``reward_policy`` for the
    project's policy. The engine fills in the identity and novelty of a defect
    before the evaluation. It never calls an evaluator for an unreliable
    observation (see ``DetectionResult.is_reliable``), so no policy can teach
    the bandit from one.
    """

    def evaluate(
        self,
        case: "MutationCase",
        execution: NetworkExchange,
        detection: DetectionResult,
    ) -> Optional[float]:
        """Return one finite reward, or None when nothing reliable was learned."""
