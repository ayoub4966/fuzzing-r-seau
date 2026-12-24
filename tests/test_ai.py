import base64
import hashlib
import json
import random
import socket
import threading
import time

import pytest

from ai import experiment
from ai.ai_engine import AIEngine
from ai.bandit import MAX_INITIAL_ATTEMPTS, EpsilonGreedyBandit
from ai.defect_registry import (
    DefectRegistry,
    defect_fingerprint,
    defect_signature,
)
from ai.detection import AnomalyDetector, CONTROL_LOGIN_PAYLOAD, DetectionResult
from ai.mutation_strategies import (
    DEFAULT_FIELD_LENGTH_LIMIT,
    build_login_payload,
    default_strategies,
)
from ai.network_client import NetworkClient, NetworkExchange
from ai.replay import ReplayAttempt, ReplayResult, load_defect_report, replay_defect
from ai.reporting import AIReportWriter
from ai.reward_policy import RewardPolicy


ARMS = (
    "length",
    "boundary",
    "character",
    "separator",
    "repetition",
    "type_substitution",
)


@pytest.fixture(autouse=True)
def only_local_connections(monkeypatch):
    """Guarantee that no test can ever reach the laboratory server."""
    connect = socket.create_connection

    def guarded(address, *args, **kwargs):
        assert address[0] == "127.0.0.1", "non-local connection: {}".format(address)
        return connect(address, *args, **kwargs)

    monkeypatch.setattr(socket, "create_connection", guarded)


@pytest.mark.parametrize("epsilon", [-0.01, 1.01, float("nan"), float("inf")])
def test_bandit_rejects_invalid_epsilon(epsilon):
    with pytest.raises(ValueError):
        EpsilonGreedyBandit(ARMS, epsilon=epsilon)


def test_bandit_rejects_bool_epsilon():
    with pytest.raises(TypeError):
        EpsilonGreedyBandit(ARMS, epsilon=True)


def test_untried_arms_are_explored_before_exploitation():
    bandit = EpsilonGreedyBandit(ARMS, epsilon=0.0, rng=random.Random(10))
    selected = [bandit.select_arm() for _ in ARMS]
    assert set(selected) == set(ARMS)
    assert all(
        stats["selections"] == 1 and stats["reward_observations"] == 0
        for stats in bandit.get_statistics().values()
    )


def test_epsilon_zero_exploits_highest_mean_after_initial_exploration():
    bandit = EpsilonGreedyBandit(ARMS, epsilon=0.0, rng=random.Random(4))
    for arm in ARMS:
        bandit.update(arm, 0.1)
    bandit.update("character", 0.9)

    assert bandit.select_arm() == "character"


def test_epsilon_one_continues_exploring_tested_arms():
    bandit = EpsilonGreedyBandit(ARMS, epsilon=1.0, rng=random.Random(5))
    for arm in ARMS:
        bandit.update(arm, 0.0)

    selected = {bandit.select_arm() for _ in range(30)}
    assert len(selected) > 1


def test_bandit_updates_selection_count_and_incremental_mean():
    bandit = EpsilonGreedyBandit(("length",), epsilon=0.0)
    bandit.update("length", 0.2)
    bandit.update("length", 0.8)

    assert bandit.get_statistics()["length"] == {
        "selections": 2,
        "reward_observations": 2,
        "mean_reward": pytest.approx(0.5),
    }


@pytest.mark.parametrize("reward", [float("nan"), float("inf"), float("-inf")])
def test_bandit_rejects_non_finite_rewards(reward):
    bandit = EpsilonGreedyBandit(("length",))
    with pytest.raises(ValueError):
        bandit.update("length", reward)


@pytest.mark.parametrize("reward", [True, "1.0", None])
def test_bandit_rejects_non_numeric_rewards(reward):
    bandit = EpsilonGreedyBandit(("length",))
    with pytest.raises(TypeError):
        bandit.update("length", reward)


def test_bandit_rejects_unknown_arm():
    bandit = EpsilonGreedyBandit(("length",))
    with pytest.raises(KeyError):
        bandit.update("unknown", 1.0)


def test_bandit_reset_clears_all_statistics():
    bandit = EpsilonGreedyBandit(("length",))
    bandit.update("length", 0.5)
    bandit.reset()

    assert bandit.get_statistics()["length"] == {
        "selections": 0,
        "reward_observations": 0,
        "mean_reward": 0.0,
    }


def test_bandit_statistics_round_trip_json(tmp_path):
    path = tmp_path / "nested" / "bandit.json"
    bandit = EpsilonGreedyBandit(ARMS, epsilon=0.25, rng=random.Random(2))
    bandit.update("length", 0.75)
    bandit.update("length", 0.25)
    bandit.update("separator", -0.5)
    bandit.save(path)

    restored = EpsilonGreedyBandit.load(path, rng=random.Random(2))
    assert restored.epsilon == 0.25
    assert restored.arms == ARMS
    assert restored.get_statistics() == bandit.get_statistics()


def test_bandit_load_rejects_malformed_json(tmp_path):
    path = tmp_path / "broken.json"
    path.write_text("{not json", encoding="utf-8")
    with pytest.raises(ValueError):
        EpsilonGreedyBandit.load(path)


def test_login_seed_keeps_the_existing_wire_format():
    assert build_login_payload("ayoub", "1234") == b"LOGIN|ayoub|1234\n"
    assert CONTROL_LOGIN_PAYLOAD == b"LOGIN|ayoub|1234\n"


def test_all_six_strategies_generate_bytes_without_network():
    strategies = default_strategies()
    assert set(strategies) == set(ARMS)

    for strategy in strategies.values():
        payload = strategy.mutate(
            "ayoub",
            "1234",
            random.Random(11),
            DEFAULT_FIELD_LENGTH_LIMIT,
        )
        assert isinstance(payload, bytes)
        assert payload.startswith(b"LOGIN")


def test_character_strategy_includes_non_ascii_and_control_characters():
    strategy = default_strategies()["character"]
    payloads = {
        strategy.mutate("ayoub", "1234", random.Random(seed), 100)
        for seed in range(100)
    }
    decoded = [payload.decode("utf-8") for payload in payloads]
    assert any("é" in payload for payload in decoded)
    assert any("\x00" in payload or "\t" in payload for payload in decoded)


def test_separator_strategy_changes_protocol_structure():
    strategy = default_strategies()["separator"]
    payloads = {
        strategy.mutate("ayoub", "1234", random.Random(seed), 100)
        for seed in range(20)
    }
    assert b"LOGIN|ayoub|1234\n" not in payloads
    assert any(payload.count(b"|") != 2 for payload in payloads)


def test_engine_associates_reward_with_originating_strategy():
    bandit = EpsilonGreedyBandit(ARMS, epsilon=0.0, rng=random.Random(1))
    engine = AIEngine(
        bandit=bandit,
        rng=random.Random(2),
    )
    cases = [engine.next_case() for _ in ARMS]
    assert len({case.strategy_name for case in cases}) == len(ARMS)

    selected_case = cases[3]
    engine.submit_reward(selected_case.case_id, 0.75)

    statistics = bandit.get_statistics()
    assert statistics[selected_case.strategy_name] == {
        "selections": 1,
        "reward_observations": 1,
        "mean_reward": 0.75,
    }
    assert sum(item["selections"] for item in statistics.values()) == len(ARMS)


def test_engine_rejects_unknown_and_reused_case_ids():
    engine = AIEngine(rng=random.Random(1))
    with pytest.raises(KeyError):
        engine.submit_reward("unknown", 0.2)

    case = engine.next_case()
    engine.submit_reward(case.case_id, 0.2)
    with pytest.raises(KeyError):
        engine.submit_reward(case.case_id, 0.3)


def test_engine_keeps_case_pending_when_reward_is_invalid():
    engine = AIEngine(rng=random.Random(1))
    case = engine.next_case()

    with pytest.raises(ValueError):
        engine.submit_reward(case.case_id, float("nan"))

    assert engine._pending_cases[case.case_id] == case
    assert engine.bandit.get_statistics()[case.strategy_name] == {
        "selections": 1,
        "reward_observations": 0,
        "mean_reward": 0.0,
    }


def test_engine_cancels_bandit_selection_when_mutation_fails():
    class BrokenStrategy:
        def mutate(self, username, password, rng, max_field_length):
            raise RuntimeError("mutation failed")

    engine = AIEngine(
        bandit=EpsilonGreedyBandit(("broken",), epsilon=0.0),
        strategies={"broken": BrokenStrategy()},
    )
    with pytest.raises(RuntimeError, match="mutation failed"):
        engine.next_case()

    assert engine.bandit.get_statistics()["broken"] == {
        "selections": 0,
        "reward_observations": 0,
        "mean_reward": 0.0,
    }


def test_network_client_rejects_non_bytes_payload():
    client = NetworkClient(host="127.0.0.1", port=9000)
    with pytest.raises(TypeError):
        client.exchange("LOGIN|ayoub|1234\n")


class FakeLoginServer:
    """Loopback-only test server that can respond or hold a request open."""

    def __init__(self, respond_to_control=True):
        self.respond_to_control = respond_to_control
        self._stop = threading.Event()
        self._listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._listener.bind(("127.0.0.1", 0))
        self._listener.listen()
        self._listener.settimeout(0.05)
        self.host, self.port = self._listener.getsockname()
        self._workers = []
        self._thread = threading.Thread(target=self._serve, daemon=True)
        self._thread.start()

    def _handle_connection(self, connection):
        with connection:
            connection.settimeout(0.5)
            received = bytearray()
            try:
                while b"\n" not in received:
                    chunk = connection.recv(4096)
                    if not chunk:
                        break
                    received.extend(chunk)
            except socket.timeout:
                pass

            is_control = bytes(received) == CONTROL_LOGIN_PAYLOAD
            if is_control and self.respond_to_control:
                connection.sendall(b"OK|LOGIN_RECEIVED\n")
            else:
                self._stop.wait(0.1)

    def _serve(self):
        while not self._stop.is_set():
            try:
                connection, _ = self._listener.accept()
            except socket.timeout:
                continue
            except OSError:
                return
            worker = threading.Thread(
                target=self._handle_connection,
                args=(connection,),
                daemon=True,
            )
            self._workers.append(worker)
            worker.start()

    def close(self):
        self._stop.set()
        self._listener.close()
        self._thread.join(timeout=1.0)
        for worker in self._workers:
            worker.join(timeout=1.0)


def test_network_client_exchanges_payload_with_loopback_server():
    server = FakeLoginServer()
    try:
        client = NetworkClient(
            server.host,
            server.port,
            connect_timeout=0.5,
            send_timeout=0.5,
            receive_timeout=0.5,
        )
        exchange = client.exchange(CONTROL_LOGIN_PAYLOAD)
    finally:
        server.close()

    assert exchange.status == "response"
    assert exchange.connected
    assert exchange.bytes_sent == len(CONTROL_LOGIN_PAYLOAD)
    assert exchange.response == b"OK|LOGIN_RECEIVED\n"


def test_network_client_distinguishes_response_timeout():
    server = FakeLoginServer()
    try:
        client = NetworkClient(
            server.host,
            server.port,
            connect_timeout=0.5,
            send_timeout=0.5,
            receive_timeout=0.02,
        )
        exchange = client.exchange(b"LOGIN|mutated|value\n")
    finally:
        server.close()

    assert exchange.status == "response_timeout"
    assert exchange.connected
    assert exchange.bytes_sent == len(exchange.payload)


def test_detector_confirms_single_case_timeout_when_controls_respond():
    server = FakeLoginServer()
    try:
        client = NetworkClient(
            server.host,
            server.port,
            connect_timeout=0.5,
            send_timeout=0.5,
            receive_timeout=0.02,
        )
        exchange = client.exchange(b"LOGIN|mutated|value\n")
        result = AnomalyDetector(client).analyze(exchange)
    finally:
        server.close()

    assert result.anomaly_type == "TIMEOUT"
    assert result.status == "confirmed"
    assert len(result.control_probes) == 2
    assert all(probe.status == "response" for probe in result.control_probes)


def test_detector_suspects_hang_when_both_controls_time_out():
    server = FakeLoginServer(respond_to_control=False)
    try:
        client = NetworkClient(
            server.host,
            server.port,
            connect_timeout=0.5,
            send_timeout=0.5,
            receive_timeout=0.02,
        )
        exchange = client.exchange(b"LOGIN|mutated|value\n")
        result = AnomalyDetector(client).analyze(exchange)
    finally:
        server.close()

    assert result.anomaly_type == "HANG"
    assert result.status == "suspected"
    assert all(probe.status == "response_timeout" for probe in result.control_probes)


class ScriptedProbeClient:
    def __init__(self, results):
        self._results = iter(results)

    def exchange(self, payload):
        return next(self._results)


def test_detector_never_confirms_crash_from_tcp_refusals_alone():
    mutation = NetworkExchange(
        "connect_timeout", b"LOGIN|fuzz|1234\n", b"", False, 0.1, 0, "timeout"
    )
    refused = NetworkExchange(
        "connection_refused",
        CONTROL_LOGIN_PAYLOAD,
        b"",
        False,
        0.01,
        0,
        "refused",
    )
    result = AnomalyDetector(
        ScriptedProbeClient((refused, refused))
    ).analyze(mutation)

    assert result.anomaly_type == "CRASH"
    assert result.status == "suspected"


def test_detector_treats_connect_timeouts_as_indeterminate():
    mutation = NetworkExchange(
        "connect_timeout", b"LOGIN|fuzz|1234\n", b"", False, 0.1, 0, "timeout"
    )
    timed_out = NetworkExchange(
        "connect_timeout",
        CONTROL_LOGIN_PAYLOAD,
        b"",
        False,
        0.1,
        0,
        "timeout",
    )
    result = AnomalyDetector(
        ScriptedProbeClient((timed_out, timed_out))
    ).analyze(mutation)

    assert result.anomaly_type == "INDETERMINATE"
    assert result.status == "indeterminate"


def test_ai_report_contains_exact_payload_and_strategy(tmp_path):
    engine = AIEngine(rng=random.Random(6))
    case = engine.next_case()
    exchange = NetworkExchange(
        "response",
        case.payload,
        b"OK\n",
        True,
        0.01,
        len(case.payload),
    )
    detection = AnomalyDetector(
        ScriptedProbeClient(())
    ).analyze(exchange)
    report_path = AIReportWriter(tmp_path).write(
        case,
        exchange,
        detection,
        "127.0.0.1",
        9000,
    )
    report = json.loads(report_path.read_text(encoding="utf-8"))

    assert report["strategy"] == case.strategy_name
    assert report["test_case_number"] == case.test_case_number
    assert base64.b64decode(report["payload"]["data"]) == case.payload
    assert report["payload"]["hex"] == case.payload.hex()
    assert report["payload"]["length_bytes"] == len(case.payload)


class FixedRewardEvaluator:
    def evaluate(self, case, execution, detection):
        assert case.payload == execution.payload
        return 0.5


def test_network_campaign_uses_injected_reward_and_updates_matching_arm(tmp_path):
    server = FakeLoginServer()
    try:
        client = NetworkClient(
            server.host,
            server.port,
            connect_timeout=0.5,
            send_timeout=0.5,
            receive_timeout=0.05,
        )
        strategies = {"length": default_strategies()["length"]}
        bandit = EpsilonGreedyBandit(("length",), epsilon=0.0)
        statistics_path = tmp_path / "bandit.json"
        engine = AIEngine(
            bandit=bandit,
            strategies=strategies,
            statistics_path=statistics_path,
            rng=random.Random(3),
        )
        records = engine.run_network_campaign(
            1,
            client,
            AnomalyDetector(client),
            AIReportWriter(tmp_path / "ai-reports"),
            FixedRewardEvaluator(),
        )
    finally:
        server.close()

    assert len(records) == 1
    assert records[0].reward == 0.5
    assert records[0].report_path.exists()
    assert bandit.get_statistics()["length"]["selections"] == 1
    assert bandit.get_statistics()["length"]["mean_reward"] == 0.5
    assert EpsilonGreedyBandit.load(statistics_path).get_statistics() == (
        bandit.get_statistics()
    )


def test_network_campaign_requires_explicit_reward_evaluator():
    engine = AIEngine()
    client = NetworkClient("127.0.0.1", 9000)
    detector = AnomalyDetector(client)

    with pytest.raises(TypeError):
        engine.run_network_campaign(
            1,
            client,
            detector,
            AIReportWriter(),
            None,
        )


# --- Bandit: arms without a reliable reward -------------------------------


def test_arm_without_reward_is_not_exploited_as_a_zero_mean():
    bandit = EpsilonGreedyBandit(("a", "b"), epsilon=0.0, rng=random.Random(1))
    bandit.update("a", 0.0)
    for _ in range(MAX_INITIAL_ATTEMPTS):
        assert bandit.select_arm() == "b"
        bandit.discard_observation("b")

    assert {bandit.select_arm() for _ in range(20)} == {"a"}


def test_bandit_keeps_working_when_no_arm_was_ever_rewarded():
    bandit = EpsilonGreedyBandit(("a", "b"), epsilon=0.0, rng=random.Random(1))
    for _ in range(20):
        bandit.discard_observation(bandit.select_arm())

    statistics = bandit.get_statistics()
    assert sum(item["selections"] for item in statistics.values()) == 0
    assert sum(bandit.unreliable_attempts.values()) == 20
    assert all(item["mean_reward"] == 0.0 for item in statistics.values())


def test_pending_selection_is_not_persisted(tmp_path):
    bandit = EpsilonGreedyBandit(("a",))
    bandit.select_arm()
    bandit.save(tmp_path / "bandit.json")

    restored = EpsilonGreedyBandit.load(tmp_path / "bandit.json")
    assert restored.get_statistics()["a"]["selections"] == 0
    with pytest.raises(ValueError):
        restored.discard_observation("a")


def test_exploration_rate_matches_epsilon():
    bandit = EpsilonGreedyBandit(ARMS, epsilon=0.3, rng=random.Random(7))
    for arm in ARMS:
        bandit.update(arm, 1.0 if arm == "length" else 0.0)

    draws = 6000
    other = sum(bandit.select_arm() != "length" for _ in range(draws))
    # Exploration may also draw the best arm: expected rate = 0.3 * 5 / 6.
    assert other / draws == pytest.approx(0.25, abs=0.03)


def test_bandit_load_rejects_missing_epsilon(tmp_path):
    data = EpsilonGreedyBandit(("a",)).to_dict()
    del data["epsilon"]
    path = tmp_path / "bandit.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError):
        EpsilonGreedyBandit.load(path)


# --- Mutations ------------------------------------------------------------


@pytest.mark.parametrize("name", ARMS)
@pytest.mark.parametrize("limit", [1, 100, 4096])
def test_strategy_stays_within_limits_and_changes_the_seed(name, limit):
    strategy = default_strategies()[name]
    payloads = {
        strategy.mutate("ayoub", "1234", random.Random(seed), limit)
        for seed in range(200)
    }
    assert len(payloads) > 3
    assert build_login_payload("ayoub", "1234") not in payloads
    for payload in payloads:
        assert payload.startswith(b"LOGIN") and payload.endswith(b"\n")
        assert len(payload) <= 4096 + len(b"LOGIN|ayoub|\n")
        if name not in ("separator", "character"):
            assert payload.count(b"|") == 2
            assert payload.count(b"\n") == 1


def test_character_strategy_covers_every_control_and_separator():
    strategy = default_strategies()["character"]
    fields = b"".join(
        strategy.mutate("ayoub", "1234", random.Random(seed), 100)[6:-1]
        for seed in range(300)
    )
    for character in (b"\x00", b"\r", b"\n", b"\t", b"||", "é".encode()):
        assert character in fields


# --- Network client -------------------------------------------------------


def test_default_connect_timeout_reveals_a_refused_connection():
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]

    exchange = NetworkClient("127.0.0.1", port).exchange(b"x")
    assert exchange.status == "connection_refused"
    assert not exchange.connected


def test_client_reports_a_reset_separately_from_a_network_error(monkeypatch):
    class ResetSocket:
        def __enter__(self):
            return self

        def __exit__(self, *_):
            return False

        def settimeout(self, _):
            pass

        def send(self, data):
            return len(data)

        def recv(self, _):
            raise ConnectionResetError("reset")

    monkeypatch.setattr(socket, "create_connection", lambda *a, **k: ResetSocket())
    exchange = NetworkClient("127.0.0.1", 9000).exchange(b"abc")
    assert (exchange.status, exchange.bytes_sent) == ("connection_reset", 3)


# --- Detection ------------------------------------------------------------

DISCONNECTED = ("connection_refused", "connect_timeout", "network_error")
MUTATION = b"LOGIN|" + b"C" * 64 + b"|1234\n"


def make_exchange(status, payload=MUTATION, bytes_sent=None):
    connected = status not in DISCONNECTED
    if bytes_sent is None:
        bytes_sent = len(payload) if connected else 0
    response = b"OK|LOGIN_RECEIVED\n" if status == "response" else b""
    return NetworkExchange(status, payload, response, connected, 0.01, bytes_sent)


def detect(mutation, *probes):
    return AnomalyDetector(
        ScriptedProbeClient([make_exchange(p, CONTROL_LOGIN_PAYLOAD) for p in probes])
    ).analyze(mutation)


@pytest.mark.parametrize(
    "mutation, probe, expected, attributable",
    [
        ("connection_closed", "connection_refused", "CRASH", True),
        ("connection_reset", "connection_refused", "CRASH", True),
        ("response_timeout", "connection_refused", "CRASH", True),
        ("connection_refused", "connection_refused", "CRASH", False),
        ("connect_timeout", "connection_refused", "CRASH", False),
        ("response_timeout", "response_timeout", "HANG", True),
        ("response_timeout", "response", "TIMEOUT", True),
        ("connection_closed", "response", "CONNECTION_CLOSED", False),
        ("connection_reset", "response", "CONNECTION_CLOSED", False),
        ("network_error", "response", "NETWORK_ERROR", False),
        ("connection_refused", "response", "NETWORK_ERROR", False),
        ("network_error", "connection_refused", "INDETERMINATE", False),
        ("network_error", "network_error", "INDETERMINATE", False),
        ("connection_closed", "connect_timeout", "INDETERMINATE", False),
        ("connection_closed", "response_timeout", "INDETERMINATE", False),
        ("response_timeout", "connect_timeout", "INDETERMINATE", False),
    ],
)
def test_detection_table(mutation, probe, expected, attributable):
    result = detect(make_exchange(mutation), probe, probe)
    assert (result.anomaly_type, result.attributable) == (expected, attributable)
    if expected in ("CRASH", "HANG"):
        assert result.status == "suspected"


def test_contradictory_probes_are_indeterminate():
    result = detect(
        make_exchange("response_timeout"), "response", "connection_refused"
    )
    assert result.anomaly_type == "INDETERMINATE"


def test_partially_sent_mutation_is_not_attributable():
    result = detect(
        make_exchange("connection_reset", bytes_sent=3),
        "connection_refused",
        "connection_refused",
    )
    assert result.anomaly_type == "CRASH"
    assert not result.attributable


# --- Reward policy --------------------------------------------------------


def make_defect(anomaly_type, status, is_new, attributable=True):
    return DetectionResult(
        anomaly_type, status, "", attributable=attributable, is_new=is_new
    )


@pytest.mark.parametrize("anomaly_type", ["CRASH", "HANG", "TIMEOUT"])
def test_policy_treats_the_three_defect_types_equally(anomaly_type):
    policy = RewardPolicy(1.0, 0.4, 0.8, 0.3, 0.1)

    def reward(status, is_new):
        return policy.evaluate(None, None, make_defect(anomaly_type, status, is_new))

    assert reward("confirmed", True) == 1.0
    assert reward("confirmed", False) == 0.4
    assert reward("suspected", True) == 0.8
    assert reward("suspected", False) == 0.3


@pytest.mark.parametrize(
    "detection, expected",
    [
        (DetectionResult("NONE", "normal", ""), 0.0),
        (DetectionResult("CONNECTION_CLOSED", "indeterminate", ""), None),
        (DetectionResult("INDETERMINATE", "indeterminate", ""), None),
        (DetectionResult("NETWORK_ERROR", "indeterminate", ""), None),
        (DetectionResult("UNKNOWN", "confirmed", ""), None),
        (make_defect("CRASH", "suspected", None, attributable=False), None),
        (make_defect("CRASH", "indeterminate", True), None),
    ],
)
def test_policy_ignores_unreliable_observations(detection, expected):
    assert RewardPolicy().evaluate(None, None, detection) == expected


def test_policy_refuses_to_guess_novelty():
    with pytest.raises(ValueError):
        RewardPolicy().evaluate(None, None, make_defect("HANG", "suspected", None))


@pytest.mark.parametrize(
    "values, error",
    [
        ({"new_confirmed": float("nan")}, ValueError),
        ({"new_confirmed": float("inf")}, ValueError),
        ({"new_confirmed": 2.0}, ValueError),
        ({"no_defect": -0.1}, ValueError),
        ({"known_confirmed": 1.0}, ValueError),
        ({"known_suspected": 0.6}, ValueError),
        ({"new_confirmed": 0.9}, ValueError),
        ({"new_confirmed": "1"}, TypeError),
        ({"new_confirmed": True}, TypeError),
    ],
)
def test_policy_rejects_incoherent_values(values, error):
    with pytest.raises(error):
        RewardPolicy(**values)


# --- Duplicates -----------------------------------------------------------


@pytest.mark.parametrize(
    "payload, alteration",
    [
        (b"LOGIN|" + b"C" * 64 + b"|1234\n", "username=longer[64-127]"),
        (b"LOGIN|" + b"b" * 100 + b"|1234\n", "username=longer[64-127]"),
        (b"LOGIN|ayoub|\n", "password=empty"),
        (b"LOGIN|ayoub|12\x0034\n", "password=special(nul)[4-7]"),
        (b"LOGIN|4youb|1234\n", "username=substituted[4-7]"),
        (b"LOGIN|1234|ayoub\n", "structure=field_order"),
        (b"LOGIN||ayoub|1234\n", "structure=separator_doubled"),
        (b"LOGIN;ayoub|1234\n", "structure=separator_replaced"),
        (b"LOGINayoub|1234\n", "structure=separator_missing"),
        (b"LOGIN|ay|oub|1234\n", "structure=separator_added"),
        (b"HELLO|ayoub|1234\n", "structure=command"),
        (b"LOGIN|a|1234\n", "username=shorter[1-1]"),
        (b"LOGIN|ayoub\xff\r|1234\n", "username=special(cr+non_ascii)[4-7]"),
        (b"LOGIN|ayoub|1234\n", "unchanged"),
    ],
)
def test_defect_signature(payload, alteration):
    assert defect_signature("CRASH", payload, "ayoub", "1234") == "CRASH:" + alteration


def timeout_defect(registry, payload, anomaly_type="TIMEOUT"):
    detection = registry.annotate(
        make_defect(anomaly_type, "confirmed", None), payload, "ayoub", "1234"
    )
    registry.record(detection)
    return detection


def test_exact_duplicate_requires_the_same_type_and_the_same_bytes():
    registry = DefectRegistry()
    first = timeout_defect(registry, MUTATION)
    assert first.fingerprint == "TIMEOUT:" + hashlib.sha256(MUTATION).hexdigest()

    same = timeout_defect(registry, MUTATION)
    one_more_byte = timeout_defect(registry, MUTATION.replace(b"C|", b"CC|"))
    other_type = timeout_defect(registry, MUTATION, "HANG")
    assert (first.novelty, first.is_new) == ("new", True)
    assert (same.novelty, same.is_new) == ("exact_duplicate", False)
    assert (one_more_byte.novelty, one_more_byte.is_new) == ("similar", False)
    assert one_more_byte.signature == first.signature
    assert one_more_byte.fingerprint != first.fingerprint
    assert other_type.novelty == "new"
    assert (len(registry), registry.exact_case_count) == (2, 3)


@pytest.mark.parametrize(
    "first, second",
    [
        (b"LOGIN|ay7oub|1234\n", b"LOGIN|" + b"a" * 200 + b"|1234\n"),
        (b"LOGIN|" + b"a" * 63 + b"|1234\n", b"LOGIN|" + b"a" * 64 + b"|1234\n"),
        (b"LOGIN|ay\x00oub|1234\n", b"LOGIN|ay\roub|1234\n"),
        (b"LOGIN|ay!oub|1234\n", "LOGIN|ayéoub|1234\n".encode()),
        (b"LOGINayoub|1234\n", b"LOGIN;ayoub|1234\n"),
        (b"LOGIN||ayoub|1234\n", b"LOGIN|ay|oub|1234\n"),
        (b"LOGIN|" + b"a" * 64 + b"|1234\n", b"LOGIN|ayoub|" + b"1" * 64 + b"\n"),
    ],
)
def test_different_alterations_are_not_false_duplicates(first, second):
    registry = DefectRegistry()
    assert timeout_defect(registry, first).novelty == "new"
    assert timeout_defect(registry, second).novelty == "new"


def test_registry_ignores_a_report_whose_payload_was_altered(tmp_path):
    run_campaign(
        make_engine(tmp_path), SimulatedTarget("response_timeout"), tmp_path, 1
    )
    path = next((tmp_path / "reports").glob("ai-case-*.json"))
    report = json.loads(path.read_text(encoding="utf-8"))
    report["payload"]["length_bytes"] += 1
    path.write_text(json.dumps(report), encoding="utf-8")

    registry = DefectRegistry.from_reports(tmp_path / "reports", "192.0.2.1", 9000)
    assert (len(registry), registry.exact_case_count) == (0, 0)


def test_registry_only_tracks_attributable_defects():
    registry = DefectRegistry()
    for detection in (
        DetectionResult("NONE", "normal", ""),
        make_defect("CRASH", "suspected", None, attributable=False),
    ):
        annotated = registry.annotate(detection, MUTATION, "ayoub", "1234")
        registry.record(annotated)
        assert annotated.signature is None
    assert len(registry) == 0


# --- Orchestration --------------------------------------------------------


class SimulatedTarget:
    """Client double: scripted mutation results and a controllable target."""

    host = "192.0.2.1"
    port = 9000
    connect_timeout = send_timeout = receive_timeout = 1.0

    def __init__(self, *mutations, after=None):
        self.mutations = list(mutations)
        self.after = after or {}
        self.probe_status = "response"
        self.sent = []

    def exchange(self, payload):
        if payload == CONTROL_LOGIN_PAYLOAD:
            status = self.probe_status
            if isinstance(status, list):
                status = status.pop(0) if len(status) > 1 else status[0]
            return make_exchange(status, payload)
        self.sent.append(payload)
        status = self.mutations.pop(0) if self.mutations else "response"
        self.probe_status = self.after.get(len(self.sent), self.probe_status)
        return make_exchange(status, payload)


def make_engine(tmp_path, arm="length"):
    return AIEngine(
        bandit=EpsilonGreedyBandit((arm,), epsilon=0.0),
        strategies={arm: default_strategies()[arm]},
        statistics_path=tmp_path / "bandit.json",
        rng=random.Random(3),
    )


def run_campaign(engine, target, tmp_path, count, evaluator=None, **options):
    options.setdefault("recovery_delay", 0)
    return engine.run_network_campaign(
        count,
        target,
        options.pop("detector", None) or AnomalyDetector(target),
        options.pop("reporter", None) or AIReportWriter(tmp_path / "reports"),
        evaluator or RewardPolicy(),
        **options,
    )


def read_cases(tmp_path):
    return [
        json.loads(path.read_text(encoding="utf-8"))
        for path in sorted((tmp_path / "reports").glob("ai-case-*.json"))
    ]


def assert_consistent(engine, tmp_path, selections, observations):
    statistics = engine.bandit.get_statistics()["length"]
    assert engine._pending_cases == {}
    assert engine.bandit._pending_selections == {"length": 0}
    assert statistics["selections"] == selections
    assert statistics["reward_observations"] == observations
    if (tmp_path / "bandit.json").is_file():
        saved = EpsilonGreedyBandit.load(tmp_path / "bandit.json")
        assert saved.get_statistics() == engine.bandit.get_statistics()
        assert saved.unreliable_attempts == engine.bandit.unreliable_attempts


def test_crash_stops_the_campaign_and_keeps_its_evidence(tmp_path):
    engine = make_engine(tmp_path)
    target = SimulatedTarget(
        "response", "connection_closed", after={2: "connection_refused"}
    )
    records = run_campaign(engine, target, tmp_path, 10)

    assert [record.detection.anomaly_type for record in records] == ["NONE", "CRASH"]
    assert [record.reward for record in records] == [0.0, 1.0]
    assert len(target.sent) == 2  # Nothing is sent to a stopped server.
    assert engine.last_campaign.stop_reason == "target_unavailable"
    assert len(read_cases(tmp_path)) == 2
    assert_consistent(engine, tmp_path, 2, 2)


def test_single_timeout_does_not_stop_the_campaign(tmp_path):
    engine = make_engine(tmp_path)
    records = run_campaign(
        engine, SimulatedTarget("response_timeout"), tmp_path, 3
    )
    assert records[0].detection.anomaly_type == "TIMEOUT"
    assert len(records) == 3
    assert engine.last_campaign.stop_reason == "completed"


def test_campaign_resumes_when_the_target_recovers(tmp_path):
    engine = make_engine(tmp_path)
    target = SimulatedTarget(
        "response_timeout",
        after={1: ["response_timeout"] * 4 + ["response"]},
    )
    records = run_campaign(engine, target, tmp_path, 2)
    assert [r.detection.anomaly_type for r in records] == ["HANG", "NONE"]
    assert engine.last_campaign.stop_reason == "completed"


@pytest.mark.parametrize(
    "probes, reason",
    [
        ("connect_timeout", "target_unavailable"),
        (["response", "connection_closed"] * 3, "target_state_indeterminate"),
    ],
)
def test_campaign_does_not_start_on_an_unverified_target(tmp_path, probes, reason):
    engine = make_engine(tmp_path)
    target = SimulatedTarget()
    target.probe_status = probes
    assert run_campaign(engine, target, tmp_path, 3) == []
    assert target.sent == []
    assert engine.last_campaign.stop_reason == reason
    assert_consistent(engine, tmp_path, 0, 0)


def test_unreliable_observation_does_not_teach_the_bandit(tmp_path):
    engine = make_engine(tmp_path)
    records = run_campaign(engine, SimulatedTarget("network_error"), tmp_path, 1)

    assert records[0].reward is None
    assert read_cases(tmp_path)[0]["reward"] is None
    assert_consistent(engine, tmp_path, 0, 0)


class GenerousEvaluator:
    """Custom evaluator that would reward anything."""

    def evaluate(self, case, execution, detection):
        return 1.0


@pytest.mark.parametrize(
    "mutation, after",
    [
        ("network_error", None),
        ("connection_refused", "connection_refused"),  # CRASH, not attributable
        ("connection_closed", "connect_timeout"),  # INDETERMINATE
        ("connection_closed", None),  # CONNECTION_CLOSED
        ("connection_reset", None),  # CONNECTION_CLOSED
    ],
)
def test_engine_blocks_unreliable_rewards_from_any_evaluator(
    tmp_path, mutation, after
):
    engine = make_engine(tmp_path)
    run_campaign(engine, SimulatedTarget(), tmp_path, 1, GenerousEvaluator())
    target = SimulatedTarget(mutation, after={1: after} if after else None)
    records = run_campaign(engine, target, tmp_path, 1, GenerousEvaluator())

    assert records[0].reward is None
    assert engine.bandit.get_statistics()["length"]["mean_reward"] == 1.0
    assert engine.bandit.unreliable_attempts == {"length": 1}
    assert_consistent(engine, tmp_path, 1, 1)


def test_duplicate_earns_less_and_history_survives_a_restart(tmp_path):
    first = run_campaign(
        make_engine(tmp_path, "separator"),
        SimulatedTarget("response_timeout"),
        tmp_path,
        1,
    )
    assert (first[0].detection.is_new, first[0].reward) == (True, 1.0)

    history = DefectRegistry.from_reports(tmp_path / "reports", "192.0.2.1", 9000)
    other_target = DefectRegistry.from_reports(tmp_path / "reports", "192.0.2.2", 9000)
    assert (len(history), len(other_target)) == (1, 0)

    detection = history.annotate(
        make_defect("TIMEOUT", "confirmed", None),
        first[0].case.payload,
        "ayoub",
        "1234",
    )
    assert detection.is_new is False
    assert RewardPolicy().evaluate(None, None, detection) == 0.5


def test_registry_skips_a_corrupted_report(tmp_path):
    (tmp_path / "ai-case-1.json").write_text("{broken", encoding="utf-8")
    (tmp_path / "ai-case-2.json").write_text("[]", encoding="utf-8")
    assert len(DefectRegistry.from_reports(tmp_path, "192.0.2.1", 9000)) == 0


class Failing:
    """Delegate to a real component, except for one method that fails."""

    def __init__(self, component, method, error):
        self._component, self._method, self._error = component, method, error

    def __getattr__(self, name):
        if name != self._method:
            return getattr(self._component, name)

        def fail(*args, **kwargs):
            raise self._error

        return fail


@pytest.mark.parametrize("error", [RuntimeError("boom"), KeyboardInterrupt()])
@pytest.mark.parametrize("step", ["network", "detection", "evaluation", "report"])
def test_failure_at_any_step_cancels_the_selection(tmp_path, step, error):
    engine = make_engine(tmp_path)
    run_campaign(engine, SimulatedTarget(), tmp_path, 1)

    target = SimulatedTarget()
    detector = AnomalyDetector(target)
    reporter = AIReportWriter(tmp_path / "reports")
    evaluator = RewardPolicy()
    if step == "network":
        target = Failing(target, "exchange", error)
    elif step == "detection":
        detector = Failing(detector, "analyze", error)
    elif step == "evaluation":
        evaluator = Failing(evaluator, "evaluate", error)
    else:
        reporter = Failing(reporter, "write", error)

    with pytest.raises(type(error)):
        run_campaign(
            engine, target, tmp_path, 3, evaluator,
            detector=detector, reporter=reporter,
        )
    assert engine.last_campaign.stop_reason == (
        "interrupted" if isinstance(error, KeyboardInterrupt) else "error"
    )
    assert len(read_cases(tmp_path)) == 1
    assert_consistent(engine, tmp_path, 1, 1)


@pytest.mark.parametrize("reward", [float("nan"), float("inf"), "x", True])
def test_invalid_reward_reaches_neither_report_nor_bandit(tmp_path, reward):
    class InvalidEvaluator:
        def evaluate(self, case, execution, detection):
            return reward

    engine = make_engine(tmp_path)
    with pytest.raises((TypeError, ValueError)):
        run_campaign(engine, SimulatedTarget(), tmp_path, 1, InvalidEvaluator())
    assert read_cases(tmp_path) == []
    assert_consistent(engine, tmp_path, 0, 0)


def test_failed_statistics_save_is_undone_and_flagged(tmp_path, monkeypatch):
    engine = make_engine(tmp_path)
    run_campaign(engine, SimulatedTarget(), tmp_path, 1)

    def fail(path):
        raise PermissionError("locked")

    monkeypatch.setattr(engine.bandit, "save", fail)
    with pytest.raises(PermissionError):
        run_campaign(engine, SimulatedTarget("response_timeout"), tmp_path, 1)

    applied = {r["detection"]["anomaly_type"]: r["reward_applied"]
               for r in read_cases(tmp_path)}
    assert applied == {"NONE": True, "TIMEOUT": False}
    assert_consistent(engine, tmp_path, 1, 1)


# --- Reports and command line ---------------------------------------------


def test_failed_report_leaves_no_partial_file(tmp_path, monkeypatch):
    engine = make_engine(tmp_path)

    def fail(source, destination):
        raise OSError("disk full")

    monkeypatch.setattr("ai.reporting.os.replace", fail)
    with pytest.raises(OSError):
        run_campaign(engine, SimulatedTarget(), tmp_path, 1)
    assert list((tmp_path / "reports").iterdir()) == []


def test_report_only_claims_reproduction_when_data_allow_it(tmp_path):
    engine = make_engine(tmp_path)
    run_campaign(
        engine,
        SimulatedTarget("response_timeout", "network_error", "response"),
        tmp_path,
        3,
    )
    reports = {r["detection"]["anomaly_type"]: r for r in read_cases(tmp_path)}
    defect = reports["TIMEOUT"]
    assert defect["reproduction"]["possible"]
    assert not defect["reproduction"]["verified"]
    assert defect["timeouts_seconds"]["receive"] == 1.0
    assert not reports["NETWORK_ERROR"]["reproduction"]["possible"]
    assert not reports["NONE"]["reproduction"]["possible"]


def test_campaign_summary_counts_defects_over_time(tmp_path):
    engine = make_engine(tmp_path)
    run_campaign(
        engine,
        SimulatedTarget(
            "response_timeout",
            "response",
            "response_timeout",
            "connection_closed",
            after={4: "connection_refused"},
        ),
        tmp_path,
        9,
    )
    path = AIReportWriter(tmp_path).write_summary(
        engine.last_campaign, "192.0.2.1", 9000, {"seed": 3}
    )
    summary = json.loads(path.read_text(encoding="utf-8"))

    assert (summary["requested_cases"], summary["executed_cases"]) == (9, 4)
    assert summary["stop_reason"] == "target_unavailable"
    assert summary["defects"]["total"] == 3
    assert summary["defects"]["by_type"] == {"CRASH": 1, "HANG": 0, "TIMEOUT": 2}
    times = [item["elapsed_seconds"] for item in summary["timeline"]]
    assert len(times) == 3 and times == sorted(times)
    assert summary["conditions"]["seed"] == 3
    defects = summary["defects"]
    assert defects["confirmed"]["by_type"] == {"CRASH": 0, "HANG": 0, "TIMEOUT": 2}
    assert defects["suspected"]["by_type"] == {"CRASH": 1, "HANG": 0, "TIMEOUT": 0}
    assert defects["confirmed"]["total"] + defects["suspected"]["total"] == 3
    assert sum(defects["by_novelty"].values()) == 3
    fingerprints = {item["fingerprint"] for item in summary["timeline"]}
    assert defects["distinct_exact_cases"] == len(fingerprints)
    assert summary["history_at_start"] == {"known_exact_cases": 0, "known_signatures": 0}


@pytest.mark.parametrize(
    "epsilon, mode", [(1.0, "uniform_ai_strategies"), (0.1, "epsilon_greedy")]
)
def test_summary_never_claims_to_be_the_boofuzz_baseline(tmp_path, epsilon, mode):
    engine = make_engine(tmp_path)
    engine.bandit.set_epsilon(epsilon)
    run_campaign(engine, SimulatedTarget(), tmp_path, 1)
    path = AIReportWriter(tmp_path).write_summary(
        engine.last_campaign, "192.0.2.1", 9000
    )
    selection = json.loads(path.read_text(encoding="utf-8"))["selection"]
    assert (selection["mode"], selection["epsilon"]) == (mode, epsilon)
    assert selection["is_boofuzz_baseline"] is False


def test_summary_records_the_history_known_at_start(tmp_path):
    run_campaign(
        make_engine(tmp_path), SimulatedTarget("response_timeout"), tmp_path, 1
    )
    engine = make_engine(tmp_path)
    registry = DefectRegistry.from_reports(tmp_path / "reports", "192.0.2.1", 9000)
    run_campaign(engine, SimulatedTarget(), tmp_path, 1, registry=registry)
    assert engine.last_campaign.known_signatures_at_start == 1
    assert engine.last_campaign.known_exact_cases_at_start == 1


@pytest.fixture
def cli(tmp_path):
    server = FakeLoginServer()
    options = [
        "--host", server.host, "--port", str(server.port),
        "--receive-timeout", "0.03",
        "--statistics", str(tmp_path / "bandit.json"),
        "--reports", str(tmp_path / "reports"),
        "--seed", "1",
    ]
    yield lambda *extra: experiment.main([*extra, *options])
    server.close()


def test_cli_campaign_then_resume_then_replay(tmp_path, cli, capsys):
    assert cli("--network", "--count", "6") == 0
    first = read_cases(tmp_path)
    assert {case["detection"]["anomaly_type"] for case in first} == {"TIMEOUT"}
    assert {case["strategy"] for case in first} == set(ARMS)

    assert cli("--network", "--count", "2", "--epsilon", "0.4") == 0
    saved = EpsilonGreedyBandit.load(tmp_path / "bandit.json")
    assert saved.epsilon == 0.4
    assert sum(s["selections"] for s in saved.get_statistics().values()) == 8

    assert cli("--network", "--count", "1") == 0
    assert EpsilonGreedyBandit.load(tmp_path / "bandit.json").epsilon == 0.4
    assert len(list((tmp_path / "reports").glob("ai-campaign-*.json"))) == 3

    before = (tmp_path / "bandit.json").read_bytes()
    report = next((tmp_path / "reports").glob("ai-case-1-*.json"))
    assert cli("--replay", str(report)) == 0
    assert "REPRODUIT" in capsys.readouterr().out
    assert (tmp_path / "bandit.json").read_bytes() == before


def test_cli_rejects_a_corrupted_statistics_file(tmp_path, cli):
    (tmp_path / "bandit.json").write_text("{broken", encoding="utf-8")
    with pytest.raises(SystemExit):
        cli("--network", "--count", "1")
    assert (tmp_path / "bandit.json").read_text(encoding="utf-8") == "{broken"


def test_cli_generation_is_offline_and_reproducible(monkeypatch, capsys):
    def forbidden(*args, **kwargs):
        raise AssertionError("network access")

    monkeypatch.setattr(socket, "create_connection", forbidden)
    outputs = []
    for _ in range(2):
        assert experiment.main(["--generate-only", "--count", "12", "--seed", "5"]) == 0
        outputs.append(capsys.readouterr().out)
    assert outputs[0] == outputs[1]
    assert len(outputs[0].splitlines()) == 12


def test_ai_package_does_not_depend_on_the_classic_fuzzer():
    import ast
    from pathlib import Path

    for source in Path(experiment.__file__).parent.glob("*.py"):
        for node in ast.walk(ast.parse(source.read_text(encoding="utf-8"))):
            names = []
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                names = [node.module or ""]
            assert not any(
                name.split(".")[0] in ("boofuzz", "fuzzer", "subprocess")
                for name in names
            )


# --- Offline generation ---------------------------------------------------


def capture_engine(monkeypatch):
    engines = []

    class CapturedEngine(AIEngine):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            engines.append(self)

    monkeypatch.setattr(experiment, "AIEngine", CapturedEngine)
    return engines


@pytest.mark.parametrize("failure", [None, RuntimeError("boom"), KeyboardInterrupt()])
def test_generation_leaves_no_pending_case_and_no_trace(
    tmp_path, monkeypatch, failure
):
    path = tmp_path / "bandit.json"
    bandit = EpsilonGreedyBandit(ARMS)
    bandit.update("length", 0.5)
    bandit.save(path)
    before = path.read_bytes()

    engines = capture_engine(monkeypatch)
    if failure is not None:
        generate = AIEngine.next_case

        def fail_on_fifth(engine):
            if len(engine._pending_cases) == 4:
                raise failure
            return generate(engine)

        monkeypatch.setattr(experiment.AIEngine, "next_case", fail_on_fifth)

    arguments = ["--generate-only", "--count", "20", "--statistics", str(path)]
    if failure is None:
        assert experiment.main(arguments) == 0
    else:
        with pytest.raises(type(failure)):
            experiment.main(arguments)

    engine = engines[0]
    assert engine._pending_cases == {}
    assert set(engine.bandit._pending_selections.values()) == {0}
    assert all(
        values == {"selections": 0, "reward_observations": 0, "mean_reward": 0.0}
        for values in engine.bandit.get_statistics().values()
    )
    assert path.read_bytes() == before
    assert list(tmp_path.iterdir()) == [path]


# --- Replay ---------------------------------------------------------------


@pytest.fixture
def defect_report(tmp_path):
    run_campaign(
        make_engine(tmp_path), SimulatedTarget("response_timeout"), tmp_path, 1
    )
    return next((tmp_path / "reports").glob("ai-case-*.json"))


def replay(path, *mutations, count=3, after=None):
    source = load_defect_report(path)
    target = SimulatedTarget(*mutations, after=after)
    result = replay_defect(source, target, AnomalyDetector(target), count, 2, 0)
    assert set(target.sent) <= {source.payload}
    return result, target


@pytest.mark.parametrize(
    "mutations, status, counts",
    [
        (["response_timeout"] * 3, "repeated", (3, 0, 0)),
        (["response_timeout", "response", "response"], "observed", (1, 2, 0)),
        (["response_timeout", "response_timeout", "response"], "observed", (2, 1, 0)),
        (["response_timeout", "network_error", "network_error"], "observed", (1, 0, 2)),
        (["response_timeout", "network_error", "response_timeout"], "repeated", (2, 0, 1)),
        (["response"] * 3, "not_verified", (0, 3, 0)),
        (["network_error"] * 3, "not_verified", (0, 0, 3)),
    ],
)
def test_replay_status_reflects_the_evidence(defect_report, mutations, status, counts):
    result, target = replay(defect_report, *mutations)
    outcomes = ("reproduced", "not_reproduced", "inconclusive")
    assert result.status == status
    assert tuple(result.count(outcome) for outcome in outcomes) == counts
    assert len(target.sent) == 3


def test_single_successful_replay_is_only_observed(defect_report):
    result, _ = replay(defect_report, "response_timeout", count=1)
    assert result.status == "observed"


def test_other_defect_is_not_a_reproduction(defect_report):
    result, target = replay(
        defect_report, "connection_closed", after={1: "connection_refused"}
    )
    assert result.status == "not_verified"
    assert result.count("not_reproduced") == 1
    assert result.stop_reason == "target_unavailable"
    assert len(target.sent) == 1  # Nothing is sent to a stopped server.


def test_interrupted_replay_keeps_its_evidence(defect_report):
    source = load_defect_report(defect_report)
    target = SimulatedTarget("response_timeout")
    detector = AnomalyDetector(target)
    calls = []

    def wait(attempts, delay):
        calls.append(1)
        if len(calls) == 2:
            raise KeyboardInterrupt
        return "available"

    detector.wait_until_available = wait
    result = replay_defect(source, target, detector, 3, 1, 0)
    assert (result.status, result.stop_reason) == ("observed", "interrupted")


def test_replay_report_is_separate_and_leaves_the_original_untouched(defect_report):
    before = defect_report.read_bytes()
    source = load_defect_report(defect_report)
    result, _ = replay(defect_report, "response_timeout", "response_timeout", count=2)
    path = AIReportWriter(defect_report.parent).write_replay(source, result)
    record = json.loads(path.read_text(encoding="utf-8"))

    assert path.name.startswith("ai-replay-")
    assert defect_report.read_bytes() == before
    assert record["source_report"]["sha256"] == hashlib.sha256(before).hexdigest()
    assert record["reproduction"]["status"] == "repeated"
    assert len(record["attempts"]) == 2
    assert base64.b64decode(record["payload"]["data"]) == source.payload
    assert record["fingerprint"] == defect_fingerprint("TIMEOUT", source.payload)
    # A replay is not a discovery: it must not feed the defect history.
    history = DefectRegistry.from_reports(defect_report.parent, "192.0.2.1", 9000)
    assert history.exact_case_count == 1


@pytest.mark.parametrize(
    "section, key, value",
    [
        ("payload", "data", "%%%"),
        ("payload", "data", "TE9HSU4K"),
        ("payload", "hex", "00"),
        ("payload", "length_bytes", 1),
        ("payload", "encoding", "hex"),
        ("detection", "fingerprint", "TIMEOUT:00"),
        ("detection", "anomaly_type", "NONE"),
        ("detection", "attributable", False),
        ("reproduction", "possible", False),
        ("timeouts_seconds", "receive", None),
        ("target", "ip", ""),
    ],
)
def test_cli_refuses_an_inconsistent_report_before_sending(
    defect_report, monkeypatch, section, key, value
):
    def forbidden(*args, **kwargs):
        raise AssertionError("network access")

    monkeypatch.setattr(socket, "create_connection", forbidden)
    report = json.loads(defect_report.read_text(encoding="utf-8"))
    report[section][key] = value
    defect_report.write_text(json.dumps(report), encoding="utf-8")
    with pytest.raises(SystemExit) as error:
        experiment.main(["--replay", str(defect_report)])
    assert error.value.code == 2


@pytest.mark.parametrize(
    "option, value",
    [
        ("--host", "192.168.238.10"),
        ("--port", "9001"),
        ("--receive-timeout", "9"),
        ("--connect-timeout", "9"),
        ("--send-timeout", "9"),
        ("--replay-count", "0"),
    ],
)
def test_cli_replay_refuses_other_conditions_than_the_report(
    defect_report, monkeypatch, option, value
):
    def forbidden(*args, **kwargs):
        raise AssertionError("network access")

    monkeypatch.setattr(socket, "create_connection", forbidden)
    with pytest.raises(SystemExit) as error:
        experiment.main(["--replay", str(defect_report), option, value])
    assert error.value.code == 2


def test_cli_replay_uses_the_target_and_timeouts_of_the_report(tmp_path, cli):
    assert cli("--network", "--count", "1") == 0
    report = next((tmp_path / "reports").glob("ai-case-*.json"))
    replays = tmp_path / "replays"
    # No --host, --port or timeout: the default is the laboratory server.
    assert experiment.main(["--replay", str(report), "--reports", str(replays)]) == 0

    record = json.loads(next(replays.iterdir()).read_text(encoding="utf-8"))
    original = json.loads(report.read_text(encoding="utf-8"))
    assert record["target"] == original["target"]
    assert record["timeouts_seconds"] == original["timeouts_seconds"]
    assert record["reproduction"]["executed_attempts"] == 3


# --- Unreliable observations ----------------------------------------------

EXCHANGE_STATUSES = (
    "response",
    "connection_closed",
    "connection_reset",
    "response_timeout",
    "send_timeout",
    "network_error",
    "connection_refused",
    "connect_timeout",
)
# The only situations that may teach something: (mutation, both probes).
RELIABLE_SITUATIONS = {
    ("connection_closed", "connection_refused"): "CRASH",
    ("connection_reset", "connection_refused"): "CRASH",
    ("response_timeout", "connection_refused"): "CRASH",
    ("response_timeout", "response_timeout"): "HANG",
    ("response_timeout", "response"): "TIMEOUT",
}


class ScriptedCaseTarget(SimulatedTarget):
    """Healthy before the mutation, then answering two scripted probes."""

    def __init__(self, mutation, probes, partial):
        super().__init__()
        self.mutation, self.partial = mutation, partial
        self.probes = ["response", "response", *probes]

    def exchange(self, payload):
        if payload == CONTROL_LOGIN_PAYLOAD:
            return make_exchange(self.probes.pop(0), payload)
        return make_exchange(self.mutation, payload, 3 if self.partial else None)


@pytest.mark.parametrize("mutation", EXCHANGE_STATUSES)
def test_only_attributable_evidence_ever_changes_the_statistics(tmp_path, mutation):
    """Try every probe pair, with an evaluator that always returns 1.0."""
    before = {"selections": 1, "reward_observations": 1, "mean_reward": 0.5}
    partial_choices = (False,)
    if mutation != "response" and mutation not in DISCONNECTED:
        partial_choices = (False, True)

    for first in EXCHANGE_STATUSES:
        for second in EXCHANGE_STATUSES:
            for partial in partial_choices:
                engine = make_engine(tmp_path)
                engine.statistics_path = None
                engine.bandit.update("length", 0.5)
                record = run_campaign(
                    engine,
                    ScriptedCaseTarget(mutation, (first, second), partial),
                    tmp_path,
                    1,
                    GenerousEvaluator(),
                )[0]
                expected = (
                    RELIABLE_SITUATIONS.get((mutation, first))
                    if first == second and not partial
                    else None
                )
                statistics = engine.bandit.get_statistics()["length"]
                if mutation == "response":
                    assert record.detection.anomaly_type == "NONE"
                    assert record.reward == 1.0
                elif expected is not None:
                    assert record.detection.anomaly_type == expected
                    assert (record.detection.attributable, record.reward) == (True, 1.0)
                else:
                    assert not record.detection.is_reliable
                    assert record.reward is None
                    assert statistics == before


class ClosingServer:
    """Loopback server that answers controls and hangs up on anything else."""

    def __init__(self):
        self._listener = socket.create_server(("127.0.0.1", 0))
        self.host, self.port = self._listener.getsockname()
        self._thread = threading.Thread(target=self._serve, daemon=True)
        self._thread.start()

    def _serve(self):
        while True:
            try:
                connection, _ = self._listener.accept()
            except OSError:
                return
            with connection:
                if connection.recv(4096) == CONTROL_LOGIN_PAYLOAD:
                    connection.sendall(b"OK|LOGIN_RECEIVED\n")

    def close(self):
        self._listener.close()


def test_normal_tcp_close_teaches_nothing_over_a_real_connection(tmp_path):
    server = ClosingServer()
    try:
        client = NetworkClient(server.host, server.port, receive_timeout=1.0)
        engine = make_engine(tmp_path)
        records = run_campaign(engine, client, tmp_path, 2, GenerousEvaluator())
    finally:
        server.close()

    for record in records:
        assert record.execution.status == "connection_closed"
        assert record.execution.bytes_sent == len(record.case.payload)
        assert record.detection.anomaly_type == "CONNECTION_CLOSED"
        assert record.detection.status == "indeterminate"
        assert record.reward is None
    assert engine.last_campaign.stop_reason == "completed"
    assert_consistent(engine, tmp_path, 0, 0)


def test_close_after_a_partial_send_is_not_attributable():
    exchange = make_exchange("connection_reset", bytes_sent=3)
    closed = detect(exchange, "response", "response")
    crashed = detect(exchange, "connection_refused", "connection_refused")
    assert (closed.anomaly_type, closed.is_reliable) == ("CONNECTION_CLOSED", False)
    assert (crashed.anomaly_type, crashed.is_reliable) == ("CRASH", False)


def test_unreliable_attempts_are_saved_and_still_bound_the_initial_trials(tmp_path):
    bandit = EpsilonGreedyBandit(("a", "b"), epsilon=0.0, rng=random.Random(1))
    bandit.update("a", 0.0)
    for _ in range(MAX_INITIAL_ATTEMPTS):
        assert bandit.select_arm() == "b"
        bandit.discard_observation("b")
    bandit.save(tmp_path / "bandit.json")

    restored = EpsilonGreedyBandit.load(tmp_path / "bandit.json", random.Random(1))
    assert restored.unreliable_attempts == {"a": 0, "b": MAX_INITIAL_ATTEMPTS}
    assert restored.get_statistics()["b"]["selections"] == 0
    assert {restored.select_arm() for _ in range(20)} == {"a"}


def test_bandit_file_without_unreliable_counter_is_still_loaded(tmp_path):
    data = EpsilonGreedyBandit(("a",)).to_dict()
    del data["unreliable_attempts"]
    path = tmp_path / "bandit.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    assert EpsilonGreedyBandit.load(path).unreliable_attempts == {"a": 0}


@pytest.mark.parametrize("value", [None, {}, {"a": -1}, {"a": True}, {"a": 1.5}])
def test_bandit_load_rejects_an_invalid_unreliable_counter(tmp_path, value):
    data = EpsilonGreedyBandit(("a",)).to_dict()
    data["unreliable_attempts"] = value
    path = tmp_path / "bandit.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError):
        EpsilonGreedyBandit.load(path)


# --- Replay: restarts and failures ----------------------------------------


def make_defect_report(tmp_path, anomaly_type):
    mutation, probe = {
        "CRASH": ("connection_closed", "connection_refused"),
        "HANG": ("response_timeout", "response_timeout"),
    }[anomaly_type]
    run_campaign(
        make_engine(tmp_path), SimulatedTarget(mutation, after={1: probe}), tmp_path, 1
    )
    path = next((tmp_path / "reports").glob("ai-case-*.json"))
    assert load_defect_report(path).anomaly_type == anomaly_type
    return path, mutation, probe


@pytest.mark.parametrize("anomaly_type", ["CRASH", "HANG"])
@pytest.mark.parametrize(
    "restarts, status, executed, reason",
    [
        (2, "repeated", 3, "completed"),
        (1, "repeated", 2, "target_unavailable"),
        (0, "observed", 1, "target_unavailable"),
    ],
)
def test_replay_with_restarts_between_attempts(
    tmp_path, anomaly_type, restarts, status, executed, reason
):
    path, mutation, probe = make_defect_report(tmp_path, anomaly_type)
    before = path.read_bytes()
    # Two probes classify the defect, two find the target down, then it is back.
    after = {number: [probe] * 4 + ["response"] for number in range(1, restarts + 1)}
    after[restarts + 1] = probe
    result, target = replay(path, *[mutation] * 3, after=after)

    assert (result.status, result.stop_reason) == (status, reason)
    assert result.count("reproduced") == executed == len(target.sent)
    assert path.read_bytes() == before


def test_crash_hidden_by_a_quick_restart_is_inconclusive(tmp_path):
    path, mutation, _ = make_defect_report(tmp_path, "CRASH")
    result, _ = replay(path, *[mutation] * 3)
    assert result.status == "not_verified"
    assert (result.count("inconclusive"), result.count("not_reproduced")) == (3, 0)


@pytest.mark.parametrize(
    "error, reason, message",
    [
        (RuntimeError("boom"), "error", "RuntimeError: boom"),
        (KeyboardInterrupt(), "interrupted", None),
    ],
)
@pytest.mark.parametrize("step", ["exchange", "analyze"])
def test_failed_replay_keeps_and_reports_finished_attempts(
    defect_report, caplog, step, error, reason, message
):
    before = defect_report.read_bytes()
    source = load_defect_report(defect_report)
    target = SimulatedTarget("response_timeout", "response_timeout")
    detector = AnomalyDetector(target)
    component = target if step == "exchange" else detector
    original, mutations = getattr(component, step), []

    def fail_on_second_mutation(argument):
        if argument != CONTROL_LOGIN_PAYLOAD:
            mutations.append(argument)
            if len(mutations) == 2:
                raise error
        return original(argument)

    setattr(component, step, fail_on_second_mutation)
    result = replay_defect(source, target, detector, 3, 1, 0)
    path = AIReportWriter(defect_report.parent).write_replay(source, result)
    record = json.loads(path.read_text(encoding="utf-8"))

    outcomes = [attempt["outcome"] for attempt in record["attempts"]]
    # An exchange whose analysis failed is kept too, without any conclusion.
    unfinished = ["inconclusive"] if step == "analyze" else []
    assert outcomes == ["reproduced"] + unfinished
    assert record["reproduction"]["status"] == "observed"
    assert record["reproduction"]["stop_reason"] == reason
    assert record["reproduction"]["error"] == message
    assert ("boom" in caplog.text) == (reason == "error")
    assert defect_report.read_bytes() == before


def test_cli_reports_a_replay_error_and_shows_unsaved_evidence(
    tmp_path, cli, monkeypatch, capsys
):
    assert cli("--network", "--count", "1") == 0
    report = next((tmp_path / "reports").glob("ai-case-*.json"))
    analyze, calls = AnomalyDetector.analyze, []

    def fail_on_third(detector, exchange):
        calls.append(1)
        if len(calls) == 3:
            raise RuntimeError("boom")
        return analyze(detector, exchange)

    monkeypatch.setattr(AnomalyDetector, "analyze", fail_on_third)
    assert cli("--replay", str(report)) == 1  # Two successes, but an error.
    assert len(list((tmp_path / "reports").glob("ai-replay-*.json"))) == 1
    assert "RuntimeError: boom" in capsys.readouterr().out

    def full_disk(source, destination):
        raise OSError("disk full")

    monkeypatch.setattr("ai.reporting.os.replace", full_disk)
    with pytest.raises(OSError):
        cli("--replay", str(report))
    assert "3 reproduit(s)" in capsys.readouterr().out


# --- Report integrity -----------------------------------------------------


def edit_report(path, change):
    report = json.loads(path.read_text(encoding="utf-8"))
    change(report)
    path.write_text(json.dumps(report), encoding="utf-8")


def drop_fingerprint(report):
    del report["detection"]["fingerprint"]


@pytest.mark.parametrize(
    "change",
    [
        lambda r: r["detection"].update(fingerprint="TIMEOUT:00"),
        lambda r: r["detection"].update(fingerprint=None),
        lambda r: r["detection"].update(anomaly_type="CRASH"),
        lambda r: r["detection"].update(anomaly_type="NONE"),
        lambda r: r["detection"].update(attributable=False),
        lambda r: r["payload"].update(hex="00"),
        lambda r: r["payload"].update(
            data="TE9HSU4K", hex=b"LOGIN\n".hex(), length_bytes=6
        ),
        drop_fingerprint,
        lambda r: r.update(schema_version=99),
        lambda r: r.update(schema_version="2"),
        lambda r: r.pop("schema_version"),
    ],
)
def test_altered_or_unknown_report_is_never_counted(defect_report, caplog, change):
    edit_report(defect_report, change)
    history = DefectRegistry.from_reports(defect_report.parent, "192.0.2.1", 9000)
    assert (len(history), history.exact_case_count) == (0, 0)
    assert defect_report.name in caplog.text
    with pytest.raises(ValueError):
        load_defect_report(defect_report)


def test_report_written_before_the_fingerprint_remains_valid(defect_report, caplog):
    def previous_format(report):
        for key in ("fingerprint", "novelty"):
            del report["detection"][key]
        report["detection"]["signature"] = "TIMEOUT:username=longer"

    edit_report(defect_report, previous_format)
    history = DefectRegistry.from_reports(defect_report.parent, "192.0.2.1", 9000)
    assert history.exact_case_count == 1
    assert caplog.text == ""
    assert load_defect_report(defect_report).anomaly_type == "TIMEOUT"


@pytest.mark.parametrize("sent_completely, known", [(True, 1), (False, 0)])
def test_first_report_format_is_counted_but_cannot_be_replayed(
    defect_report, caplog, sent_completely, known
):
    def first_format(report):
        report["schema_version"] = 1
        for key in ("attributable", "signature", "is_new", "fingerprint", "novelty"):
            del report["detection"][key]
        for key in ("timeouts_seconds", "reproduction", "reward_applied"):
            del report[key]
        if not sent_completely:
            report["execution"]["bytes_sent"] -= 1

    edit_report(defect_report, first_format)
    history = DefectRegistry.from_reports(defect_report.parent, "192.0.2.1", 9000)
    assert history.exact_case_count == known
    assert caplog.text == ""
    with pytest.raises(ValueError):  # Its timeouts were not recorded.
        load_defect_report(defect_report)
