"""A dependency-free epsilon-greedy multi-armed bandit."""

import json
import math
import os
import random
import tempfile
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Dict, Iterable, Optional, Tuple, Union


DEFAULT_EPSILON = 0.1  # Provisional: to be validated experimentally.

# An arm whose results are all unreliable never gets a first reward. Bounding
# its forced trials keeps it from monopolising the campaign.
MAX_INITIAL_ATTEMPTS = 3


@dataclass
class ArmStatistics:
    """Online statistics for one mutation strategy.

    Trials whose result was too unreliable to be rewarded are not counted here:
    the bandit tracks them separately.
    """

    selections: int = 0
    reward_observations: int = 0
    mean_reward: float = 0.0


BanditState = Tuple[Dict[str, ArmStatistics], Dict[str, int], Dict[str, int]]


class EpsilonGreedyBandit:
    """Select strategies with epsilon-greedy and track their mean rewards.

    Arms without any reward are selected first, up to MAX_INITIAL_ATTEMPTS
    times each. Exploitation only compares arms with an observed reward: a mean
    of zero without observations is an absence of knowledge, not a result.
    """

    SCHEMA_VERSION = 1

    def __init__(
        self,
        arms: Iterable[str],
        epsilon: float = DEFAULT_EPSILON,
        rng: Optional[random.Random] = None,
    ) -> None:
        names = tuple(arms)
        if not names or any(not isinstance(name, str) or not name for name in names):
            raise ValueError("At least one non-empty arm name is required.")
        if len(set(names)) != len(names):
            raise ValueError("Arm names must be unique.")

        self._arms = names
        self._epsilon = self._validate_epsilon(epsilon)
        self._rng = rng if rng is not None else random.Random()
        self._statistics = {name: ArmStatistics() for name in names}
        self._pending_selections = {name: 0 for name in names}
        self._unreliable_attempts = {name: 0 for name in names}

    @staticmethod
    def _validate_epsilon(epsilon: float) -> float:
        if isinstance(epsilon, bool) or not isinstance(epsilon, (int, float)):
            raise TypeError("epsilon must be a number between 0 and 1.")
        value = float(epsilon)
        if not math.isfinite(value) or not 0.0 <= value <= 1.0:
            raise ValueError("epsilon must be finite and between 0 and 1.")
        return value

    @property
    def arms(self) -> Tuple[str, ...]:
        return self._arms

    @property
    def epsilon(self) -> float:
        return self._epsilon

    def set_epsilon(self, epsilon: float) -> None:
        """Change the exploration probability without resetting statistics."""
        self._epsilon = self._validate_epsilon(epsilon)

    def set_rng(self, rng: random.Random) -> None:
        """Replace the random source without resetting statistics."""
        self._rng = rng

    def select_arm(self) -> str:
        """Choose an untried arm, explore, or exploit the current best mean."""
        untried = [
            name
            for name in self._arms
            if self._statistics[name].reward_observations == 0
            and self._pending_selections[name] == 0
            and self._statistics[name].selections + self._unreliable_attempts[name]
            < MAX_INITIAL_ATTEMPTS
        ]
        observed = [
            name
            for name in self._arms
            if self._statistics[name].reward_observations > 0
        ]
        if untried:
            selected = self._rng.choice(untried)
        elif self._rng.random() < self._epsilon or not observed:
            selected = self._rng.choice(self._arms)
        else:
            best_mean = max(
                self._statistics[name].mean_reward for name in observed
            )
            best_arms = [
                name
                for name in observed
                if self._statistics[name].mean_reward == best_mean
            ]
            selected = self._rng.choice(best_arms)

        self._statistics[selected].selections += 1
        self._pending_selections[selected] += 1
        return selected

    def _close_pending_selection(self, arm: str) -> None:
        if arm not in self._statistics:
            raise KeyError("Unknown bandit arm: {!r}".format(arm))
        if self._pending_selections[arm] == 0:
            raise ValueError("Arm {!r} has no pending selection.".format(arm))
        self._pending_selections[arm] -= 1

    def cancel_selection(self, arm: str) -> None:
        """Undo a selection whose test case could not be completed."""
        self._close_pending_selection(arm)
        self._statistics[arm].selections -= 1

    def discard_observation(self, arm: str) -> None:
        """Close an executed selection whose result is too unreliable to reward.

        The statistics return to their values before the selection. A separate
        counter only bounds the forced initial trials of the arm.
        """
        self.cancel_selection(arm)
        self._unreliable_attempts[arm] += 1

    @property
    def unreliable_attempts(self) -> Dict[str, int]:
        """Return how many executed trials of each arm taught nothing."""
        return dict(self._unreliable_attempts)

    @staticmethod
    def validate_reward(reward: float) -> float:
        """Return a finite reward as float, or raise TypeError/ValueError."""
        if isinstance(reward, bool) or not isinstance(reward, (int, float)):
            raise TypeError("reward must be a finite number.")
        value = float(reward)
        if not math.isfinite(value):
            raise ValueError("reward must be a finite number.")
        return value

    def snapshot(self) -> "BanditState":
        """Copy the learning state so that a failed operation can be undone."""
        return (
            {name: replace(stats) for name, stats in self._statistics.items()},
            dict(self._pending_selections),
            dict(self._unreliable_attempts),
        )

    def restore(self, snapshot: "BanditState") -> None:
        """Return to a state previously copied by :meth:`snapshot`."""
        statistics, pending, unreliable = snapshot
        self._statistics = {name: replace(s) for name, s in statistics.items()}
        self._pending_selections = dict(pending)
        self._unreliable_attempts = dict(unreliable)

    def update(self, arm: str, reward: float) -> None:
        """Record one externally evaluated reward for an arm."""
        if arm not in self._statistics:
            raise KeyError("Unknown bandit arm: {!r}".format(arm))
        value = self.validate_reward(reward)

        statistics = self._statistics[arm]
        if self._pending_selections[arm] > 0:
            self._pending_selections[arm] -= 1
        else:
            statistics.selections += 1
        statistics.reward_observations += 1
        statistics.mean_reward += (
            value - statistics.mean_reward
        ) / statistics.reward_observations

    def reset(self) -> None:
        """Clear all selection and reward statistics."""
        self._statistics = {name: ArmStatistics() for name in self._arms}
        self._pending_selections = {name: 0 for name in self._arms}
        self._unreliable_attempts = {name: 0 for name in self._arms}

    def get_statistics(self) -> Dict[str, Dict[str, Union[int, float]]]:
        """Return a copy of the statistics suitable for display or testing."""
        return {
            name: {
                "selections": statistics.selections,
                "reward_observations": statistics.reward_observations,
                "mean_reward": statistics.mean_reward,
            }
            for name, statistics in self._statistics.items()
        }

    def to_dict(self) -> Dict[str, object]:
        """Serialize the state, leaving out selections that are still pending."""
        statistics = self.get_statistics()
        for name, pending in self._pending_selections.items():
            statistics[name]["selections"] -= pending
        return {
            "schema_version": self.SCHEMA_VERSION,
            "epsilon": self._epsilon,
            "arms": list(self._arms),
            "statistics": statistics,
            "unreliable_attempts": self.unreliable_attempts,
        }

    def save(self, path: Path) -> None:
        """Atomically save statistics as JSON, preserving the old file on error."""
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary_path = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                newline="\n",
                dir=str(destination.parent),
                prefix=destination.name + ".",
                suffix=".tmp",
                delete=False,
            ) as temporary_file:
                temporary_path = Path(temporary_file.name)
                json.dump(self.to_dict(), temporary_file, ensure_ascii=False, indent=2)
                temporary_file.write("\n")
                temporary_file.flush()
                os.fsync(temporary_file.fileno())
            os.replace(str(temporary_path), str(destination))
            temporary_path = None
        finally:
            if temporary_path is not None:
                try:
                    temporary_path.unlink()
                except FileNotFoundError:
                    pass

    @classmethod
    def load(
        cls,
        path: Path,
        rng: Optional[random.Random] = None,
    ) -> "EpsilonGreedyBandit":
        """Load and validate statistics previously written by :meth:`save`."""
        source = Path(path)
        try:
            data = json.loads(source.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            raise ValueError(
                "Unable to read bandit statistics from {!s}.".format(source)
            ) from error

        if not isinstance(data, dict) or data.get("schema_version") != cls.SCHEMA_VERSION:
            raise ValueError("Unsupported or malformed bandit statistics file.")

        arms = data.get("arms")
        if not isinstance(arms, list):
            raise ValueError("Bandit statistics must contain an arms list.")

        try:
            bandit = cls(arms, epsilon=data.get("epsilon"), rng=rng)
        except TypeError as error:
            raise ValueError("Bandit statistics contain an invalid epsilon.") from error
        saved_statistics = data.get("statistics")
        if not isinstance(saved_statistics, dict) or set(saved_statistics) != set(arms):
            raise ValueError("Bandit statistics do not match the configured arms.")

        for arm in arms:
            values = saved_statistics[arm]
            if not isinstance(values, dict):
                raise ValueError("Malformed statistics for arm {!r}.".format(arm))
            selections = values.get("selections")
            reward_observations = values.get("reward_observations")
            mean_reward = values.get("mean_reward")
            if (
                isinstance(selections, bool)
                or not isinstance(selections, int)
                or selections < 0
            ):
                raise ValueError("Invalid selection count for arm {!r}.".format(arm))
            if (
                isinstance(reward_observations, bool)
                or not isinstance(reward_observations, int)
                or reward_observations < 0
                or reward_observations > selections
            ):
                raise ValueError(
                    "Invalid reward count for arm {!r}.".format(arm)
                )
            if isinstance(mean_reward, bool) or not isinstance(mean_reward, (int, float)):
                raise ValueError("Invalid mean reward for arm {!r}.".format(arm))

            mean_value = float(mean_reward)
            if not math.isfinite(mean_value):
                raise ValueError("Invalid mean reward for arm {!r}.".format(arm))
            if reward_observations == 0 and mean_value != 0.0:
                raise ValueError(
                    "An arm without rewards must have a zero mean reward."
                )
            bandit._statistics[arm] = ArmStatistics(
                selections,
                reward_observations,
                mean_value,
            )

        # Files saved before this counter existed do not contain it.
        unreliable = data.get("unreliable_attempts", dict.fromkeys(arms, 0))
        if (
            not isinstance(unreliable, dict)
            or set(unreliable) != set(arms)
            or any(type(count) is not int or count < 0 for count in unreliable.values())
        ):
            raise ValueError("Invalid unreliable attempt counts.")
        bandit._unreliable_attempts = dict(unreliable)

        return bandit
