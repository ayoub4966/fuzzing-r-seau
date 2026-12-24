"""Project reward policy: learn which strategies discover target defects.

Every default value below is PROVISIONAL and must be validated experimentally.

Scale
-----
Rewards stay in [0, 1]. Epsilon-greedy only compares means, so shifting or
rescaling every value changes no decision: 0 (no defect) and 1 (new defect) are
mere anchors. The only real choice is the value of a known defect between them:

* 0 rewards novelty alone. Once the reachable defects are known, every mean
  decays towards 0 and no longer separates productive strategies from others.
* 1 rewards frequency alone. The bandit keeps replaying the first defect found.
* 0.5 makes one discovery worth two rediscoveries.

In offline simulations, values from 0.25 to 0.99 led to nearly the same choices:
once duplicates dominate, the value scales every mean alike. Epsilon matters
more, because a low epsilon can neglect rare defects. Compare several values of
both, with several seeds and an empty history, on distinct defects over time
first and on the total number of defects second.

"Known" covers exact duplicates and merely similar defects: the approximate
group decides, because replaying a message teaches as little as a close variant.

Unreliable observations
-----------------------
They earn no reward at all, rather than 0: a 0 would teach the bandit that the
strategy is bad. This covers network errors, indeterminate results, defects that
cannot be attributed to the mutation (refused connection, partial transmission)
and connections closed without an answer. In that last case, a normal rejection
cannot be told from a crash followed by a quick restart. The cost is that nothing
is learned from a server that silently closes on invalid messages. Only an actual
answer to the mutation earns ``no_defect``.

Confirmed and suspected defects
-------------------------------
The status describes the strength of the evidence, not the severity.
Without process-level access, the AI detector can never confirm a CRASH or a
HANG, whereas it can confirm a TIMEOUT. Paying suspected defects less would
therefore favour TIMEOUT over the two other categories, which the requirements
treat as equally important. The levels are separate parameters, equal by default.
"""

from dataclasses import dataclass, fields
from typing import Optional, TYPE_CHECKING

from .bandit import EpsilonGreedyBandit
from .detection import DetectionResult
from .network_client import NetworkExchange

if TYPE_CHECKING:
    from .ai_engine import MutationCase


@dataclass(frozen=True)
class RewardPolicy:
    """Configurable RewardEvaluator that treats all defect types equally."""

    new_confirmed: float = 1.0
    known_confirmed: float = 0.5
    new_suspected: float = 1.0
    known_suspected: float = 0.5
    no_defect: float = 0.0

    def __post_init__(self) -> None:
        for field in fields(self):
            value = EpsilonGreedyBandit.validate_reward(getattr(self, field.name))
            if not 0.0 <= value <= 1.0:
                raise ValueError("{} must be between 0 and 1.".format(field.name))
        if not self.new_confirmed > self.known_confirmed >= self.no_defect:
            raise ValueError(
                "Expected new_confirmed > known_confirmed >= no_defect."
            )
        if not self.new_suspected >= self.known_suspected >= self.no_defect:
            raise ValueError(
                "Expected new_suspected >= known_suspected >= no_defect."
            )
        if (
            self.new_suspected > self.new_confirmed
            or self.known_suspected > self.known_confirmed
        ):
            raise ValueError("A suspected defect cannot outweigh a confirmed one.")

    def evaluate(
        self,
        case: "MutationCase",
        execution: NetworkExchange,
        detection: DetectionResult,
    ) -> Optional[float]:
        """Return the reward, or None when the observation is unreliable."""
        if not detection.is_reliable:
            return None
        if not detection.is_defect:
            return self.no_defect
        if detection.is_new is None:
            raise ValueError("The novelty of a defect must be known to reward it.")
        if detection.status == "confirmed":
            return self.new_confirmed if detection.is_new else self.known_confirmed
        return self.new_suspected if detection.is_new else self.known_suspected
