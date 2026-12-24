"""Independent TCP-side anomaly classification for AI campaigns."""

import time
from dataclasses import dataclass
from typing import Optional, Tuple

from .mutation_strategies import build_login_payload
from .network_client import NetworkClient, NetworkExchange


DEFECT_TYPES = ("CRASH", "HANG", "TIMEOUT")
CONTROL_PROBE_COUNT = 2
CONTROL_LOGIN_PAYLOAD = build_login_payload("ayoub", "1234")


@dataclass(frozen=True)
class DetectionResult:
    """Anomaly classification and the control-probe evidence behind it.

    ``attributable`` is true only for a defect observed after the complete
    mutation was transmitted.

    The last four fields are left empty by the detector and filled in by the
    defect registry, which knows the previous defects. ``fingerprint`` is the
    exact identity of the case; ``signature`` is only an approximate group.
    """

    anomaly_type: str
    status: str
    description: str
    control_probes: Tuple[NetworkExchange, ...] = ()
    attributable: bool = False
    signature: Optional[str] = None
    is_new: Optional[bool] = None
    fingerprint: Optional[str] = None
    novelty: Optional[str] = None

    @property
    def is_defect(self) -> bool:
        """Whether a defect was observed and can be attributed to its mutation."""
        return (
            self.anomaly_type in DEFECT_TYPES
            and self.attributable
            and self.status in ("confirmed", "suspected")
        )

    @property
    def is_reliable(self) -> bool:
        """Whether the bandit may learn from this observation.

        Only an actual answer to the mutation shows the absence of a defect. A
        closed connection does not: a crash followed by a quick restart looks
        exactly like a server that rejects a message by hanging up.
        """
        return self.is_defect or self.anomaly_type == "NONE"


@dataclass(frozen=True)
class AvailabilityCheck:
    """Result of valid LOGIN probes, without any claim about its cause.

    ``state`` is "available" when every probe is answered, "unavailable" when
    none is, and "indeterminate" when the probes disagree.
    """

    state: str
    probes: Tuple[NetworkExchange, ...]


class AnomalyDetector:
    """Classify observed transport behavior without O3 or remote process access.

    This detector can suspect a crash from repeated TCP refusals, but cannot
    confirm process termination without a process-level check.
    """

    def __init__(self, client: NetworkClient) -> None:
        self.client = client

    def _run_control_probes(self) -> Tuple[NetworkExchange, ...]:
        return tuple(
            self.client.exchange(CONTROL_LOGIN_PAYLOAD)
            for _ in range(CONTROL_PROBE_COUNT)
        )

    def check_availability(self) -> AvailabilityCheck:
        """Tell whether the target answers valid LOGIN requests right now."""
        probes = self._run_control_probes()
        answered = sum(probe.status == "response" for probe in probes)
        if answered == len(probes):
            state = "available"
        elif answered == 0:
            state = "unavailable"
        else:
            state = "indeterminate"
        return AvailabilityCheck(state, probes)

    def wait_until_available(self, attempts: int, delay: float) -> str:
        """Probe the target several times before giving up on it."""
        for attempt in range(attempts):
            if attempt:
                time.sleep(delay)
            state = self.check_availability().state
            if state == "available":
                break
        return state

    def analyze(self, exchange: NetworkExchange) -> DetectionResult:
        """Check a failed or empty mutation response with two valid LOGIN probes."""
        if exchange.status == "response" and exchange.response:
            return DetectionResult(
                "NONE",
                "normal",
                "Le serveur a répondu à la mutation.",
            )

        fully_sent = (
            exchange.connected and exchange.bytes_sent == len(exchange.payload)
        )
        probes = self._run_control_probes()
        statuses = tuple(probe.status for probe in probes)
        connections = tuple(probe.connected for probe in probes)

        if len(set(statuses)) != 1 or len(set(connections)) != 1:
            return DetectionResult(
                "INDETERMINATE",
                "indeterminate",
                "Les sondes de contrôle donnent des résultats contradictoires.",
                probes,
            )

        probe_status = statuses[0]
        tcp_connected = connections[0]

        if probe_status == "response":
            if exchange.status == "response_timeout":
                return DetectionResult(
                    "TIMEOUT",
                    "confirmed",
                    "La mutation a expiré; les deux sondes LOGIN ont reçu une réponse.",
                    probes,
                    attributable=fully_sent,
                )
            if exchange.status in ("connection_closed", "connection_reset"):
                return DetectionResult(
                    "CONNECTION_CLOSED",
                    "indeterminate",
                    "La connexion de la mutation a été fermée sans réponse, "
                    "mais les sondes de contrôle fonctionnent : un rejet normal "
                    "ne peut pas être distingué d'un arrêt suivi d'un "
                    "redémarrage rapide.",
                    probes,
                )
            return DetectionResult(
                "NETWORK_ERROR",
                "indeterminate",
                "La connexion de la mutation a échoué alors que les sondes "
                "de contrôle répondent.",
                probes,
            )

        if (
            exchange.status == "response_timeout"
            and probe_status == "response_timeout"
            and tcp_connected
        ):
            return DetectionResult(
                "HANG",
                "suspected",
                "La mutation et les deux sondes valides se sont connectées "
                "mais n'ont pas reçu de réponse.",
                probes,
                attributable=fully_sent,
            )

        if probe_status == "connection_refused" and not tcp_connected:
            if exchange.connected and exchange.status in (
                "connection_closed",
                "connection_reset",
                "response_timeout",
            ):
                return DetectionResult(
                    "CRASH",
                    "suspected",
                    "La connexion de la mutation n'a donné aucune réponse, puis "
                    "les deux sondes reçoivent connection_refused; l'arrêt du "
                    "processus n'est pas vérifié.",
                    probes,
                    attributable=fully_sent,
                )
            if exchange.status in ("connection_refused", "connect_timeout"):
                return DetectionResult(
                    "CRASH",
                    "suspected",
                    "Les deux sondes reçoivent connection_refused, mais la "
                    "mutation n'a jamais été transmise : l'arrêt ne peut pas "
                    "lui être attribué.",
                    probes,
                )

        if probe_status == "connect_timeout" and not tcp_connected:
            return DetectionResult(
                "INDETERMINATE",
                "indeterminate",
                "Les sondes expirent pendant la connexion; une panne réseau "
                "ne peut pas être distinguée d'une indisponibilité du service.",
                probes,
            )

        if probe_status == "response_timeout" and tcp_connected:
            return DetectionResult(
                "INDETERMINATE",
                "indeterminate",
                "Les sondes se connectent mais leurs résultats ne permettent "
                "pas de confirmer un défaut précis.",
                probes,
            )

        return DetectionResult(
            "INDETERMINATE",
            "indeterminate",
            "Les résultats réseau ne permettent pas une classification fiable.",
            probes,
        )
