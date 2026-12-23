import base64
import errno
import json
import logging
import socket
import subprocess
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

from boofuzz import TCPSocketConnection


DEFAULT_RECV_TIMEOUT = 5.0
CONTROL_CONNECT_TIMEOUT = 2.0
CONTROL_RECV_TIMEOUT = 5.0
CONTROL_PROBE_COUNT = 2
CONTROL_LOGIN_REQUEST = b"LOGIN|ayoub|1234\n"
CRASH_DIRECTORY = Path(__file__).resolve().parents[1] / "crashes"
SSH_HOST = "192.168.238.10"
SSH_USERNAME = "ayoubtaieb"
SSH_TARGET = f"{SSH_USERNAME}@{SSH_HOST}"
SSH_PRIVATE_KEY = Path.home() / ".ssh" / "fuzzer_rhel_key"
SSH_CONNECT_TIMEOUT = 3
SSH_COMMAND_TIMEOUT = 6.0
SSH_PROCESS_COMMAND = "pgrep -af '^python3 server.py$'"
SSH_PROCESS_CHECK = (
    f"ssh -i <configured private key> -o BatchMode=yes "
    f"-o ConnectTimeout={SSH_CONNECT_TIMEOUT} {SSH_TARGET} "
    f'"{SSH_PROCESS_COMMAND}"'
)


class ObservedTCPSocketConnection(TCPSocketConnection):
    def __init__(self, host, port, send_timeout=5.0, recv_timeout=DEFAULT_RECV_TIMEOUT):
        self.recv_timeout_seconds = recv_timeout
        self.last_recv_duration = 0.0
        self.last_recv_timed_out = False
        self.last_send_attempted = None
        self.last_send_succeeded = False
        self.last_send_data = b""
        self.last_send_complete = False
        self.last_process_check_before_send = None
        self.process_check_function = None
        super().__init__(host, port, send_timeout=send_timeout, recv_timeout=recv_timeout)

    def send(self, data):
        attempted_data = bytes(data)
        self.last_send_attempted = attempted_data
        self.last_send_succeeded = False
        self.last_send_data = b""
        self.last_send_complete = False
        self.last_process_check_before_send = None
        if self.process_check_function is not None:
            self.last_process_check_before_send = self.process_check_function()

        sent = super().send(data)
        self.last_send_data = attempted_data[:sent]
        self.last_send_complete = sent == len(attempted_data)
        self.last_send_succeeded = True
        return sent

    def recv(self, max_bytes):
        started_at = time.monotonic()
        received = b""
        try:
            received = super().recv(max_bytes)
            return received
        finally:
            self.last_recv_duration = time.monotonic() - started_at
            timeout_threshold = self.recv_timeout_seconds * 0.99
            self.last_recv_timed_out = (
                not received and self.last_recv_duration >= timeout_threshold
            )


def probe_valid_login(
    host,
    port,
    connect_timeout=CONTROL_CONNECT_TIMEOUT,
    recv_timeout=CONTROL_RECV_TIMEOUT,
):
    started_at = time.monotonic()
    try:
        connection = socket.create_connection((host, port), timeout=connect_timeout)
    except socket.timeout as error:
        return _probe_result("connect_timeout", False, started_at, error=error)
    except ConnectionRefusedError as error:
        return _probe_result("connection_refused", False, started_at, error=error)
    except OSError as error:
        return _probe_result("network_error", False, started_at, error=error)

    with connection:
        connection.settimeout(recv_timeout)
        try:
            connection.sendall(CONTROL_LOGIN_REQUEST)
        except socket.timeout as error:
            return _probe_result("send_timeout", True, started_at, error=error)
        except OSError as error:
            return _probe_result("network_error", True, started_at, error=error)

        try:
            response = connection.recv(4096)
        except socket.timeout as error:
            return _probe_result("response_timeout", True, started_at, error=error)
        except OSError as error:
            return _probe_result("network_error", True, started_at, error=error)

    if response:
        result = _probe_result("responsive", True, started_at)
        result["response"] = _encode_payload(response)
        return result
    return _probe_result("connection_closed", True, started_at)


def _probe_result(status, tcp_connected, started_at, error=None):
    result = {
        "status": status,
        "tcp_connected": tcp_connected,
        "elapsed_seconds": round(time.monotonic() - started_at, 6),
    }
    if error is not None:
        result["error"] = str(error)
        if isinstance(error, OSError) and error.errno is not None:
            result["errno"] = error.errno
            result["errno_name"] = errno.errorcode.get(error.errno)
    return result


def _encode_payload(data):
    payload = bytes(data)
    return {
        "encoding": "base64",
        "data": base64.b64encode(payload).decode("ascii"),
        "hex": payload.hex(),
        "length_bytes": len(payload),
    }


def check_server_process():
    command = [
        "ssh",
        "-i",
        str(SSH_PRIVATE_KEY),
        "-o",
        "BatchMode=yes",
        "-o",
        f"ConnectTimeout={SSH_CONNECT_TIMEOUT}",
        SSH_TARGET,
        SSH_PROCESS_COMMAND,
    ]
    try:
        completed = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=SSH_COMMAND_TIMEOUT,
            check=False,
        )
    except subprocess.TimeoutExpired as error:
        return _process_check_result(
            "UNKNOWN",
            f"La commande SSH a dépassé le délai global de {SSH_COMMAND_TIMEOUT:g} s.",
            _combine_process_output(error.stdout, error.stderr),
        )
    except OSError as error:
        return _process_check_result(
            "UNKNOWN",
            f"Impossible d'exécuter SSH : {error}",
            "",
        )

    output = _combine_process_output(completed.stdout, completed.stderr)
    if completed.returncode == 0 and completed.stdout.strip():
        return _process_check_result(
            "RUNNING",
            "pgrep a trouvé le processus serveur.",
            output,
        )
    if completed.returncode == 1 and not completed.stdout.strip() and not completed.stderr.strip():
        return _process_check_result(
            "STOPPED",
            "SSH a réussi et pgrep n'a trouvé aucun processus correspondant.",
            output,
        )
    return _process_check_result(
        "UNKNOWN",
        f"Résultat SSH impossible à interpréter (code {completed.returncode}).",
        output,
    )


def _combine_process_output(stdout, stderr):
    parts = []
    for value in (stdout, stderr):
        if isinstance(value, bytes):
            value = value.decode("utf-8", errors="replace")
        if value:
            parts.append(str(value).strip())
    return "\n".join(parts)


def _process_check_result(status, reason, output):
    return {
        "status": status,
        "command": SSH_PROCESS_CHECK,
        "reason": reason,
        "output": output,
    }


class O3Detector:
    def __init__(
        self,
        connection,
        host,
        port,
        crash_directory=CRASH_DIRECTORY,
        probe_function=probe_valid_login,
        process_check_function=check_server_process,
    ):
        self.connection = connection
        self.host = host
        self.port = port
        self.crash_directory = Path(crash_directory)
        self.probe_function = probe_function
        self.process_check_function = process_check_function
        self.logger = logging.getLogger(__name__)
        self.last_successful_case = None
        self.reported_cases = set()
        if isinstance(self.connection, ObservedTCPSocketConnection):
            self.connection.process_check_function = self.process_check_function

    def detect_defect(
        self,
        target,
        fuzz_data_logger,
        session,
        test_case_context=None,
        *args,
        **kwargs
    ):
        del target, test_case_context, args, kwargs
        if not self.connection.last_send_succeeded:
            if self.connection.last_send_attempted is None:
                self._check_previous_case_after_reconnect_failure()
            else:
                self.last_successful_case = None
            self._reset_current_send_tracking()
            return

        try:
            sent_data = getattr(self.connection, "last_send_data", None)
            if sent_data is None:
                sent_data = session.last_send
            sent_data = bytes(sent_data)
            received_data = session.last_recv
            case_number = getattr(session, "total_mutant_index", None)
            case_name = getattr(session, "current_test_case_name", None)
            process_check_before = getattr(
                self.connection, "last_process_check_before_send", None
            )
            if not isinstance(process_check_before, dict):
                process_check_before = _process_check_result(
                    "UNKNOWN",
                    "Aucun état du processus n'a été capturé avant l'envoi.",
                    "",
                )
            case_evidence = {
                "sent_data": sent_data,
                "received_data": bytes(received_data) if received_data is not None else b"",
                "case_number": case_number,
                "case_name": case_name,
                "attribution_exact": (
                    case_number is not None and case_name is not None and bool(sent_data)
                ),
                "receive_duration": self.connection.last_recv_duration,
                "send_complete": getattr(self.connection, "last_send_complete", True),
                "process_check_before": process_check_before,
                "observed_at": datetime.now(timezone.utc).isoformat(),
            }
            self.last_successful_case = case_evidence

            if received_data is None:
                fuzz_data_logger.log_info("O3: aucune donnée de réception disponible; détection ignorée.")
                return

            received_data = bytes(received_data)
            if received_data:
                return

            is_timeout = self.connection.last_recv_timed_out
            probes = self._run_control_probes()
            process_check = self.process_check_function()
            case_evidence["process_check"] = process_check
            defect_type, status, description = self._classify_case(
                mutation_timed_out=is_timeout,
                probes=probes,
                process_status=process_check["status"],
                process_status_before=process_check_before["status"],
                send_complete=case_evidence["send_complete"],
                sent_data_length=len(sent_data),
                case_identity_known=(
                    case_number is not None and case_name is not None
                ),
            )
            if defect_type == "CRASH":
                self._record_suspected_crash(
                    case_evidence,
                    probes,
                    self.connection.last_recv_duration,
                    process_check,
                    status,
                    description,
                    attribution_exact=case_evidence["attribution_exact"],
                    attribution_reason=(
                        None
                        if case_evidence["attribution_exact"]
                        else "Le callback ne dispose pas d'une identité complète "
                        "du cas et d'un payload transmis."
                    ),
                )
            elif defect_type is not None:
                self._record_case_classification(
                    defect_type=defect_type,
                    status=status,
                    description=description,
                    case_evidence=case_evidence,
                    probes=probes,
                    receive_duration=self.connection.last_recv_duration,
                    process_check=process_check,
                    attribution_exact=case_evidence["attribution_exact"],
                    attribution_reason=(
                        None
                        if case_evidence["attribution_exact"]
                        else "Le callback ne dispose pas d'une identité complète "
                        "du cas et d'un payload transmis."
                    ),
                )
        finally:
            self._reset_current_send_tracking()

    def _reset_current_send_tracking(self):
        self.connection.last_send_attempted = None
        self.connection.last_send_succeeded = False
        self.connection.last_send_data = b""
        self.connection.last_send_complete = False
        self.connection.last_process_check_before_send = None
        self.connection.last_recv_timed_out = False
        self.connection.last_recv_duration = 0.0

    def _run_control_probes(self):
        return [
            self.probe_function(self.host, self.port)
            for _ in range(CONTROL_PROBE_COUNT)
        ]

    def _classify_case(
        self,
        mutation_timed_out,
        probes,
        process_status,
        process_status_before="UNKNOWN",
        send_complete=True,
        sent_data_length=0,
        case_identity_known=True,
    ):
        if len(probes) != CONTROL_PROBE_COUNT:
            return (
                "INDETERMINATE",
                "indéterminé",
                "Les deux sondes de contrôle n'ont pas fourni de résultats.",
            )

        statuses = [probe["status"] for probe in probes]
        tcp_states = [probe["tcp_connected"] for probe in probes]

        if any(not isinstance(state, bool) for state in tcp_states):
            return (
                "INDETERMINATE",
                "indéterminé",
                "Les informations de connexion des sondes sont invalides.",
            )

        if statuses[0] != statuses[1] or tcp_states[0] != tcp_states[1]:
            return (
                "INDETERMINATE",
                "indéterminé",
                "Les résultats des deux sondes de contrôle sont contradictoires.",
            )

        status = statuses[0]
        tcp_connected = tcp_states[0]
        unavailable_statuses = {"connection_refused", "connect_timeout"}
        probes_consistently_unavailable = (
            status in unavailable_statuses and not tcp_connected
        )

        if process_status_before == "RUNNING" and process_status == "STOPPED":
            if not probes_consistently_unavailable:
                return (
                    "INDETERMINATE",
                    "indéterminé",
                    "Le processus est passé de RUNNING à STOPPED, mais les "
                    "sondes ne confirment pas de façon cohérente l'indisponibilité TCP.",
                )
            if sent_data_length == 0:
                return (
                    "INDETERMINATE",
                    "indéterminé",
                    "Le processus est arrêté, mais aucun octet de mutation "
                    "n'a été confirmé comme envoyé.",
                )
            if send_complete:
                if not case_identity_known:
                    return (
                        "CRASH",
                        "suspecté",
                        "Le processus est passé de RUNNING à STOPPED après "
                        "l'envoi, mais l'identité exacte du cas est inconnue.",
                    )
                return (
                    "CRASH",
                    "confirmé",
                    "La mutation complète a été envoyée alors que le processus "
                    "était RUNNING; SSH l'a ensuite trouvé STOPPED et les deux "
                    "sondes confirment la même indisponibilité TCP.",
                )
            return (
                "CRASH",
                "suspecté",
                "Le processus est passé de RUNNING à STOPPED après l'envoi "
                "partiel d'une mutation; l'attribution reste incertaine.",
            )

        if process_status_before == "RUNNING" and process_status == "UNKNOWN":
            if (
                statuses == ["connection_refused", "connection_refused"]
                and tcp_states == [False, False]
                and sent_data_length > 0
            ):
                return (
                    "CRASH",
                    "suspecté",
                    "Les deux sondes ont reçu connection_refused après un état "
                    "SSH RUNNING, mais le contrôle SSH postérieur est UNKNOWN.",
                )

        if process_status == "STOPPED":
            if process_status_before == "STOPPED":
                reason = "Le processus était déjà STOPPED avant l'envoi."
            else:
                reason = (
                    "SSH indique STOPPED, mais l'état antérieur du processus "
                    "ne permet pas d'attribuer l'arrêt à cette mutation."
                )
            return (
                "INDETERMINATE",
                "indéterminé",
                reason,
            )

        if status in {"network_error", "connect_timeout", "send_timeout"}:
            return (
                "INDETERMINATE",
                "indéterminé",
                "Une erreur réseau empêche de classer fiablement le résultat.",
            )

        if status == "connection_refused":
            return (
                "INDETERMINATE",
                "indéterminé",
                "Les informations de connexion des sondes sont incohérentes.",
            )

        if status == "response_timeout":
            if (
                mutation_timed_out
                and tcp_connected
                and process_status_before != "STOPPED"
                and process_status == "RUNNING"
            ):
                return (
                    "HANG",
                    "suspecté",
                    "La mutation et les deux sondes LOGIN valides ont dépassé "
                    "leur délai de réponse après connexion TCP.",
                )
            return (
                "INDETERMINATE",
                "indéterminé",
                "Les sondes n'ont pas répondu, mais les conditions de "
                "classification d'un HANG ne sont pas réunies.",
            )

        if status in {"responsive", "connection_closed"} and not tcp_connected:
            return (
                "INDETERMINATE",
                "indéterminé",
                "Les informations de connexion des sondes sont incohérentes.",
            )

        if status == "responsive" and tcp_connected:
            if (
                mutation_timed_out
                and process_status_before != "STOPPED"
                and process_status == "RUNNING"
            ):
                return (
                    "TIMEOUT",
                    "observé",
                    "La mutation a dépassé le délai de réception, alors que "
                    "les deux sondes LOGIN ont répondu normalement.",
                )
            if not mutation_timed_out:
                return None, None, None
            return (
                "INDETERMINATE",
                "indéterminé",
                "Les sondes répondent, mais l'état du processus n'est pas confirmé.",
            )

        if status == "connection_closed" and tcp_connected:
            return (
                "INDETERMINATE",
                "indéterminé",
                "La mutation et les sondes n'ont fourni aucune réponse "
                "exploitable, sans preuve d'un timeout, crash ou hang.",
            )

        return (
            "INDETERMINATE",
            "indéterminé",
            "Les résultats ne permettent pas de confirmer un défaut.",
        )

    def _check_previous_case_after_reconnect_failure(self):
        if self.last_successful_case is None:
            return

        case_key = (
            self.last_successful_case["case_number"],
            self.last_successful_case["case_name"],
        )
        if case_key in self.reported_cases:
            return

        probes = self._run_control_probes()
        process_check = self.process_check_function()
        self.last_successful_case["process_check"] = process_check
        defect_type, status, description = self._classify_case(
            mutation_timed_out=False,
            probes=probes,
            process_status=process_check["status"],
            process_status_before=self.last_successful_case[
                "process_check_before"
            ]["status"],
            send_complete=self.last_successful_case["send_complete"],
            sent_data_length=len(self.last_successful_case["sent_data"]),
            case_identity_known=(
                self.last_successful_case["case_number"] is not None
                and self.last_successful_case["case_name"] is not None
            ),
        )
        if defect_type == "CRASH":
            if status == "confirmé":
                status = "suspecté"
            description += (
                " Le contrôle est intervenu après un échec de reconnexion; "
                "le dernier payload envoyé est un candidat, pas une attribution certaine."
            )
            self._record_suspected_crash(
                self.last_successful_case,
                probes,
                self.last_successful_case["receive_duration"],
                process_check,
                status,
                description,
                attribution_exact=False,
                attribution_reason=(
                    "Le contrôle a suivi un échec de reconnexion; le dernier "
                    "payload transmis est seulement un candidat."
                ),
            )
        elif defect_type is not None:
            self._record_case_classification(
                defect_type=defect_type,
                status=status,
                description=description,
                case_evidence=self.last_successful_case,
                probes=probes,
                receive_duration=self.last_successful_case["receive_duration"],
                process_check=process_check,
                attribution_exact=False,
                attribution_reason=(
                    "Le contrôle a suivi un échec de reconnexion; le dernier "
                    "payload transmis est seulement un candidat."
                ),
            )

    def _record_suspected_crash(
        self,
        case_evidence,
        probes,
        receive_duration,
        process_check,
        status,
        description,
        attribution_exact=True,
        attribution_reason=None,
    ):
        self._record_case_classification(
            defect_type="CRASH",
            status=status,
            description=description,
            case_evidence=case_evidence,
            probes=probes,
            receive_duration=receive_duration,
            process_check=process_check,
            attribution_exact=attribution_exact,
            attribution_reason=attribution_reason,
        )

    def _record_case_classification(
        self,
        defect_type,
        status,
        description,
        case_evidence,
        probes,
        receive_duration,
        process_check,
        attribution_exact=True,
        attribution_reason=None,
    ):
        case_key = (case_evidence["case_number"], case_evidence["case_name"])
        if any(value is None for value in case_key):
            case_key += (case_evidence["observed_at"],)
        if case_key in self.reported_cases:
            return

        self._record_anomaly(
            defect_type=defect_type,
            status=status,
            description=description,
            sent_data=case_evidence["sent_data"],
            received_data=case_evidence["received_data"],
            case_number=case_evidence["case_number"],
            case_name=case_evidence["case_name"],
            probes=probes,
            receive_duration=receive_duration,
            case_timestamp=case_evidence["observed_at"],
            process_check=process_check,
            process_check_before=case_evidence["process_check_before"],
            send_complete=case_evidence["send_complete"],
            attribution_exact=attribution_exact,
            attribution_reason=attribution_reason,
        )
        self.reported_cases.add(case_key)

    def _record_anomaly(
        self,
        defect_type,
        status,
        description,
        sent_data,
        received_data,
        case_number,
        case_name,
        probes,
        receive_duration,
        process_check,
        process_check_before,
        send_complete,
        attribution_exact=True,
        attribution_reason=None,
        case_timestamp=None,
    ):
        timestamp = datetime.now(timezone.utc)
        timestamp_text = timestamp.isoformat()
        case_token = (
            str(case_number)
            if attribution_exact and case_number is not None
            else "unknown"
        )
        filename = (
            f"case-{case_token}-{defect_type.lower()}-"
            f"{timestamp.strftime('%Y%m%dT%H%M%S.%fZ')}-{uuid.uuid4().hex}.json"
        )
        candidate_test_case = {
            "number": case_number,
            "name": case_name,
            "observed_at_utc": case_timestamp,
        }
        record = {
            "schema_version": 1,
            "test_case": candidate_test_case
            if attribution_exact
            else {"number": None, "name": None, "observed_at_utc": None},
            "timestamp_utc": timestamp_text,
            "defect_type": defect_type,
            "sent_data": _encode_payload(sent_data) if attribution_exact else None,
            "received_data": _encode_payload(received_data) if attribution_exact else None,
            "target": {
                "ip": self.host,
                "port": self.port,
            },
            "description": description,
            "attribution": {
                "status": "exact" if attribution_exact else "unknown",
                "reason": attribution_reason
                or (
                    "Le callback correspond au payload transmis pour ce cas."
                    if attribution_exact
                    else "Le callback est postérieur à un échec de reconnexion; "
                    "la mutation responsable ne peut pas être établie avec certitude."
                ),
                "candidate_test_case": None
                if attribution_exact
                else candidate_test_case,
                "candidate_sent_data": None
                if attribution_exact
                else _encode_payload(sent_data),
                "candidate_received_data": None
                if attribution_exact
                else _encode_payload(received_data),
            },
            "verification": {
                "receive_duration_seconds": round(receive_duration, 6),
                "send_complete": send_complete,
                "sent_data_length_bytes": len(sent_data),
                "process_status_before": process_check_before["status"],
                "process_check_before": process_check_before["command"],
                "process_check_before_reason": process_check_before["reason"],
                "process_check_before_output": process_check_before["output"],
                "process_status": process_check["status"],
                "process_check": process_check["command"],
                "process_check_reason": process_check["reason"],
                "process_check_output": process_check["output"],
                "tcp_probes": probes,
            },
            "status": status,
        }

        self.crash_directory.mkdir(parents=True, exist_ok=True)
        report_path = self.crash_directory / filename
        try:
            with report_path.open("x", encoding="utf-8", newline="\n") as report_file:
                json.dump(record, report_file, ensure_ascii=False, indent=2)
                report_file.write("\n")
        except OSError:
            self.logger.exception("Impossible d'enregistrer le rapport O3 %s.", report_path)
            raise

        self.logger.info("Anomalie O3 %s enregistrée dans %s.", defect_type, report_path)
