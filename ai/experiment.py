"""Command-line entry points for local generation and explicit network runs."""

import argparse
import importlib
import random
from dataclasses import asdict, fields
from pathlib import Path

from .ai_engine import (
    DEFAULT_RECOVERY_ATTEMPTS,
    DEFAULT_RECOVERY_DELAY,
    STOP_COMPLETED,
    AIEngine,
)
from .bandit import DEFAULT_EPSILON, EpsilonGreedyBandit
from .defect_registry import DefectRegistry
from .detection import AnomalyDetector
from .mutation_strategies import DEFAULT_FIELD_LENGTH_LIMIT, default_strategies
from .network_client import DEFAULT_CONNECT_TIMEOUT, NetworkClient
from .replay import (
    DEFAULT_REPLAY_COUNT,
    NOT_VERIFIED,
    OBSERVED,
    REPEATED,
    load_defect_report,
    replay_defect,
)
from .reporting import AIReportWriter
from .reward_policy import RewardPolicy


DEFAULT_HOST = "192.168.238.10"
DEFAULT_PORT = 9000
DEFAULT_TIMEOUTS = {
    "connect": DEFAULT_CONNECT_TIMEOUT,
    "send": 5.0,
    "receive": 5.0,
}
REPLAY_LABELS = {
    NOT_VERIFIED: "NON VÉRIFIÉ",
    OBSERVED: "OBSERVÉ, SANS RÉPÉTITION FIABLE",
    REPEATED: "REPRODUIT PLUSIEURS FOIS",
}
REWARD_NAMES = tuple(field.name for field in fields(RewardPolicy))


def _load_evaluator(specification):
    if ":" not in specification:
        raise ValueError("Evaluator must use the form module:attribute.")
    module_name, attribute_name = specification.rsplit(":", 1)
    module = importlib.import_module(module_name)
    evaluator = getattr(module, attribute_name)
    if isinstance(evaluator, type):
        evaluator = evaluator()
    if not callable(getattr(evaluator, "evaluate", None)):
        raise TypeError("The configured evaluator must implement evaluate().")
    return evaluator


def _build_parser():
    parser = argparse.ArgumentParser(
        description="Standalone LOGIN mutation generation and AI fuzzing."
    )
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument(
        "--generate-only",
        action="store_true",
        help="Generate and print local mutations without a network connection.",
    )
    modes.add_argument(
        "--network",
        action="store_true",
        help="Run a TCP campaign guided by the bandit.",
    )
    modes.add_argument(
        "--replay",
        metavar="REPORT",
        help="Send the message of one defect report again, to the target and "
        "with the timeouts recorded in that report.",
    )
    parser.add_argument(
        "--replay-count",
        type=int,
        default=DEFAULT_REPLAY_COUNT,
        help="Maximum number of replays; at least 2 are needed for a repeated "
        "reproduction (default: {}).".format(DEFAULT_REPLAY_COUNT),
    )
    parser.add_argument("--count", type=int, default=6)
    parser.add_argument(
        "--host", default=None, help="Default: {}.".format(DEFAULT_HOST)
    )
    parser.add_argument(
        "--port", type=int, default=None, help="Default: {}.".format(DEFAULT_PORT)
    )
    parser.add_argument(
        "--epsilon",
        type=float,
        default=None,
        help="Exploration rate; default: saved value, otherwise {}.".format(
            DEFAULT_EPSILON
        ),
    )
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument(
        "--max-field-length",
        type=int,
        default=DEFAULT_FIELD_LENGTH_LIMIT,
        help="Mutation boundary heuristic; not a verified server-side limit.",
    )
    parser.add_argument(
        "--connect-timeout",
        type=float,
        default=None,
        help="Default: {}. Keep it above 2.05 s: Windows needs that long to "
        "report a refusal.".format(DEFAULT_CONNECT_TIMEOUT),
    )
    parser.add_argument("--send-timeout", type=float, default=None)
    parser.add_argument("--receive-timeout", type=float, default=None)
    parser.add_argument(
        "--recovery-attempts",
        type=int,
        default=DEFAULT_RECOVERY_ATTEMPTS,
        help="Rounds of control probes before stopping on a silent target.",
    )
    parser.add_argument(
        "--recovery-delay",
        type=float,
        default=DEFAULT_RECOVERY_DELAY,
        help="Seconds between two rounds of control probes.",
    )
    parser.add_argument(
        "--reward-evaluator",
        default=None,
        help="Custom evaluator as module:attribute; default: RewardPolicy.",
    )
    for name in REWARD_NAMES:
        parser.add_argument(
            "--reward-" + name.replace("_", "-"),
            type=float,
            default=None,
            help="Between 0 and 1; default: {}. Use a new statistics file when "
            "changing the scale.".format(getattr(RewardPolicy, name)),
        )
    parser.add_argument(
        "--statistics",
        default=str(Path("results") / "ai-bandit.json"),
    )
    parser.add_argument(
        "--reports",
        default=str(Path("results") / "ai-reports"),
    )
    return parser


def _seeded_rng(seed, purpose, position):
    """Derive one stream per purpose; resuming a campaign continues the draws."""
    if seed is None:
        return random.Random()
    return random.Random("{}:{}:{}".format(seed, purpose, position))


def _build_bandit(arguments, strategies):
    """Resume saved statistics, or start with a new bandit."""
    path = Path(arguments.statistics)
    if arguments.network and path.exists():
        bandit = EpsilonGreedyBandit.load(path)
        if arguments.epsilon is not None:
            bandit.set_epsilon(arguments.epsilon)
        print("Statistiques reprises de {} (epsilon={}).".format(path, bandit.epsilon))
        return bandit
    epsilon = DEFAULT_EPSILON if arguments.epsilon is None else arguments.epsilon
    return EpsilonGreedyBandit(strategies.keys(), epsilon=epsilon)


def _build_evaluator(arguments):
    """Return the project policy, or the evaluator named by the user."""
    values = {
        name: getattr(arguments, "reward_" + name)
        for name in REWARD_NAMES
        if getattr(arguments, "reward_" + name) is not None
    }
    if arguments.reward_evaluator is None:
        return RewardPolicy(**values)
    if values:
        raise ValueError("--reward-* values only apply to the built-in policy.")
    return _load_evaluator(arguments.reward_evaluator)


def _network_client(arguments, host=DEFAULT_HOST, port=DEFAULT_PORT, timeouts=None):
    """Build a client; options left out on the command line use the defaults."""
    timeouts = timeouts or DEFAULT_TIMEOUTS
    return NetworkClient(
        host=host if arguments.host is None else arguments.host,
        port=port if arguments.port is None else arguments.port,
        **{
            name + "_timeout": value
            if getattr(arguments, name + "_timeout") is None
            else getattr(arguments, name + "_timeout")
            for name, value in timeouts.items()
        },
    )


def _load_replay(arguments):
    """Return the report and a client bound to its own target and timeouts."""
    source = load_defect_report(arguments.replay)
    recorded = {"host": source.host, "port": source.port}
    recorded.update(
        {name + "_timeout": value for name, value in source.timeouts.items()}
    )
    for name, value in recorded.items():
        requested = getattr(arguments, name)
        if requested is not None and requested != value:
            raise ValueError(
                "--{} {} differs from the report ({}): replay refused.".format(
                    name.replace("_", "-"), requested, value
                )
            )
    return source, _network_client(
        arguments, source.host, source.port, source.timeouts
    )


def _run_replay(arguments, source, client):
    """Replay a defect without reading or changing the bandit statistics."""
    print(
        "Rejeu de {} vers {}:{} ({} essai(s) au plus).".format(
            source.path.name, source.host, source.port, arguments.replay_count
        )
    )
    if source.anomaly_type != "TIMEOUT":
        print("Après chaque essai réussi, le serveur doit être relancé.")
    result = replay_defect(
        source,
        client,
        AnomalyDetector(client),
        arguments.replay_count,
        arguments.recovery_attempts,
        arguments.recovery_delay,
    )
    # Print first: the evidence stays visible even if the report cannot be saved.
    for number, attempt in enumerate(result.attempts, start=1):
        print(
            "Essai {} : {} ({}) -> {}".format(
                number,
                attempt.detection.anomaly_type,
                attempt.detection.status,
                attempt.outcome,
            )
        )
    print(
        "{} attendu : {} [{}] : {} reproduit(s), {} non reproduit(s), "
        "{} non concluant(s) ; arrêt : {}.".format(
            source.anomaly_type,
            REPLAY_LABELS[result.status],
            result.status,
            result.count("reproduced"),
            result.count("not_reproduced"),
            result.count("inconclusive"),
            result.stop_reason,
        )
    )
    if result.error is not None:
        print("Erreur pendant le rejeu : {}".format(result.error))
    path = AIReportWriter(Path(arguments.reports)).write_replay(source, result)
    print("Rapport de rejeu : {}".format(path))
    if result.stop_reason == "interrupted":
        return 130
    if result.error is not None:
        return 1
    return 0 if result.status == REPEATED else 1


def _print_campaign(summary, summary_path):
    print(
        "Campagne IA : {}/{} cas en {:.1f} s, arrêt : {}.".format(
            len(summary.records),
            summary.requested_cases,
            summary.elapsed_seconds,
            summary.stop_reason,
        )
    )
    for record in summary.records:
        print(
            "{}\t{}\t{} ({})\trécompense={}\t{}".format(
                record.case.test_case_number,
                record.case.strategy_name,
                record.detection.anomaly_type,
                record.detection.status,
                record.reward,
                record.report_path,
            )
        )
    print("Bilan : {}".format(summary_path))


def main(argv=None):
    parser = _build_parser()
    arguments = parser.parse_args(argv)
    if arguments.count <= 0:
        parser.error("--count must be greater than zero.")
    if arguments.recovery_attempts <= 0 or not 0 <= arguments.recovery_delay < 3600:
        parser.error("--recovery-attempts must be > 0, --recovery-delay in [0, 3600).")

    if arguments.replay_count <= 0:
        parser.error("--replay-count must be greater than zero.")

    if arguments.replay:
        try:
            source, client = _load_replay(arguments)
        except (ValueError, TypeError, OSError) as error:
            parser.error(str(error))
        return _run_replay(arguments, source, client)

    try:
        client = _network_client(arguments)
        detector = AnomalyDetector(client)
        strategies = default_strategies()
        bandit = _build_bandit(arguments, strategies)
        position = sum(
            values["selections"] for values in bandit.get_statistics().values()
        ) + sum(bandit.unreliable_attempts.values())
        bandit.set_rng(_seeded_rng(arguments.seed, "bandit", position))
        engine = AIEngine(
            bandit=bandit,
            strategies=strategies,
            max_field_length=arguments.max_field_length,
            statistics_path=arguments.statistics if arguments.network else None,
            rng=_seeded_rng(arguments.seed, "mutation", position),
        )
        evaluator = _build_evaluator(arguments) if arguments.network else None
    except (
        ValueError, TypeError, KeyError, OSError, ImportError, AttributeError
    ) as error:
        parser.error(str(error))

    if arguments.generate_only:
        try:
            for _ in range(arguments.count):
                case = engine.next_case()
                print(
                    "{}\t{}\t{}".format(
                        case.test_case_number,
                        case.strategy_name,
                        repr(case.payload),
                    )
                )
        finally:
            # Nothing was executed, so nothing may stay pending or be counted.
            engine.cancel_pending_cases()
        return 0

    reporter = AIReportWriter(Path(arguments.reports))
    registry = DefectRegistry.from_reports(
        reporter.directory,
        client.host,
        client.port,
        engine.username,
        engine.password,
    )
    interrupted = False
    try:
        engine.run_network_campaign(
            arguments.count,
            client,
            detector,
            reporter,
            evaluator,
            registry=registry,
            recovery_attempts=arguments.recovery_attempts,
            recovery_delay=arguments.recovery_delay,
        )
    except KeyboardInterrupt:
        interrupted = True
    finally:
        summary = engine.last_campaign
        if summary is not None:
            summary_path = reporter.write_summary(
                summary,
                client.host,
                client.port,
                {
                    "seed": arguments.seed,
                    "connect_timeout": client.connect_timeout,
                    "send_timeout": client.send_timeout,
                    "receive_timeout": client.receive_timeout,
                    "reward_evaluator": arguments.reward_evaluator
                    or asdict(evaluator),
                    "cases_before_campaign": position,
                },
            )
            _print_campaign(summary, summary_path)
    if interrupted:
        return 130
    return 0 if summary.stop_reason == STOP_COMPLETED else 3


if __name__ == "__main__":
    raise SystemExit(main())
