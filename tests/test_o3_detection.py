import base64
import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from fuzzer.o3_detection import (
    O3Detector,
    ObservedTCPSocketConnection,
    SSH_COMMAND_TIMEOUT,
    SSH_CONNECT_TIMEOUT,
    SSH_PRIVATE_KEY,
    SSH_PROCESS_COMMAND,
    SSH_TARGET,
    check_server_process,
    probe_valid_login,
)


class FakeConnection:
    def __init__(self, timed_out=False, duration=0.0):
        self.last_send_attempted = b"LOGIN|mutated|value\n"
        self.last_send_succeeded = True
        self.last_send_data = self.last_send_attempted
        self.last_send_complete = True
        self.last_process_check_before_send = None
        self.last_recv_timed_out = timed_out
        self.last_recv_duration = duration


class O3DetectionTests(unittest.TestCase):
    def create_detector(
        self,
        directory,
        probe_results,
        process_status="RUNNING",
        process_status_before="RUNNING",
    ):
        connection = FakeConnection()
        process_check = {
            "status": process_status,
            "command": "mocked SSH process check",
            "reason": "mocked process status",
            "output": "mocked pgrep output",
        }
        connection.last_process_check_before_send = {
            "status": process_status_before,
            "command": "mocked SSH process check before send",
            "reason": "mocked pre-send process status",
            "output": "mocked pre-send pgrep output",
        }
        detector = O3Detector(
            connection=connection,
            host="192.168.238.10",
            port=9000,
            crash_directory=directory,
            probe_function=Mock(side_effect=probe_results),
            process_check_function=Mock(return_value=process_check),
        )
        session = SimpleNamespace(
            last_send=connection.last_send_attempted,
            last_recv=b"",
            total_mutant_index=42,
            current_test_case_name="LOGIN:[LOGIN.username:41]",
        )
        return detector, connection, session

    def read_reports(self, directory):
        return [
            json.loads(path.read_text(encoding="utf-8"))
            for path in Path(directory).glob("*.json")
        ]

    def test_successful_response_is_not_recorded(self):
        with tempfile.TemporaryDirectory() as directory:
            detector, connection, session = self.create_detector(directory, [])
            session.last_recv = b"LOGIN|OK\n"

            detector.detect_defect(None, Mock(), session)

            self.assertEqual(list(Path(directory).glob("*.json")), [])
            self.assertFalse(connection.last_send_succeeded)

    def test_receive_timeout_is_recorded_with_reproduction_data(self):
        responsive_probe = {"status": "responsive", "tcp_connected": True}
        with tempfile.TemporaryDirectory() as directory:
            detector, connection, session = self.create_detector(
                directory, [responsive_probe, responsive_probe]
            )
            connection.last_recv_timed_out = True
            connection.last_recv_duration = 5.0

            detector.detect_defect(None, Mock(), session)

            [report] = self.read_reports(directory)
            self.assertEqual(report["defect_type"], "TIMEOUT")
            self.assertEqual(report["status"], "observé")
            self.assertEqual(report["test_case"]["number"], 42)
            self.assertEqual(
                report["test_case"]["name"],
                "LOGIN:[LOGIN.username:41]",
            )
            self.assertEqual(
                base64.b64decode(report["sent_data"]["data"]),
                b"LOGIN|mutated|value\n",
            )
            self.assertEqual(
                report["sent_data"]["hex"],
                b"LOGIN|mutated|value\n".hex(),
            )
            self.assertEqual(
                report["sent_data"]["length_bytes"],
                len(b"LOGIN|mutated|value\n"),
            )
            self.assertEqual(report["target"], {"ip": "192.168.238.10", "port": 9000})
            self.assertEqual(detector.probe_function.call_count, 2)
            self.assertEqual(
                report["attribution"]["status"],
                "exact",
            )
            self.assertEqual(
                report["verification"]["process_status_before"],
                "RUNNING",
            )
            self.assertEqual(report["verification"]["process_status"], "RUNNING")
            self.assertEqual(
                report["verification"]["process_check"],
                "mocked SSH process check",
            )
            self.assertEqual(
                report["verification"]["process_check_reason"],
                "mocked process status",
            )
            self.assertEqual(
                report["verification"]["process_check_output"],
                "mocked pgrep output",
            )

    def test_repeated_valid_probe_timeouts_only_suspect_a_hang(self):
        timeout_probe = {"status": "response_timeout", "tcp_connected": True}
        with tempfile.TemporaryDirectory() as directory:
            detector, connection, session = self.create_detector(
                directory, [timeout_probe, timeout_probe]
            )
            connection.last_recv_timed_out = True

            detector.detect_defect(None, Mock(), session)

            reports = self.read_reports(directory)
            self.assertEqual(len(reports), 1)
            self.assertEqual(reports[0]["defect_type"], "HANG")
            self.assertEqual(reports[0]["status"], "suspecté")
            self.assertEqual(reports[0]["verification"]["process_status"], "RUNNING")

    def test_hang_requires_ssh_to_confirm_process_running(self):
        timeout_probe = {"status": "response_timeout", "tcp_connected": True}
        with tempfile.TemporaryDirectory() as directory:
            detector, connection, session = self.create_detector(
                directory,
                [timeout_probe, timeout_probe],
                process_status="UNKNOWN",
            )
            connection.last_recv_timed_out = True

            detector.detect_defect(None, Mock(), session)

            [report] = self.read_reports(directory)
            self.assertEqual(report["defect_type"], "INDETERMINATE")
            self.assertEqual(report["status"], "indéterminé")

    def test_hang_classification_is_preserved_when_precheck_is_unknown(self):
        timeout_probe = {"status": "response_timeout", "tcp_connected": True}
        with tempfile.TemporaryDirectory() as directory:
            detector, connection, session = self.create_detector(
                directory,
                [timeout_probe, timeout_probe],
                process_status="RUNNING",
                process_status_before="UNKNOWN",
            )
            connection.last_recv_timed_out = True

            detector.detect_defect(None, Mock(), session)

            [report] = self.read_reports(directory)
            self.assertEqual(report["defect_type"], "HANG")

    def test_control_timeouts_without_mutation_timeout_are_indeterminate(self):
        timeout_probe = {"status": "response_timeout", "tcp_connected": True}
        with tempfile.TemporaryDirectory() as directory:
            detector, _, session = self.create_detector(
                directory, [timeout_probe, timeout_probe]
            )

            detector.detect_defect(None, Mock(), session)

            [report] = self.read_reports(directory)
            self.assertEqual(report["defect_type"], "INDETERMINATE")
            self.assertEqual(report["status"], "indéterminé")

    def test_closed_control_probes_are_indeterminate(self):
        closed_probe = {"status": "connection_closed", "tcp_connected": True}
        with tempfile.TemporaryDirectory() as directory:
            detector, connection, session = self.create_detector(
                directory, [closed_probe, closed_probe]
            )
            connection.last_recv_timed_out = True

            detector.detect_defect(None, Mock(), session)

            [report] = self.read_reports(directory)
            self.assertEqual(report["defect_type"], "INDETERMINATE")
            self.assertEqual(report["status"], "indéterminé")

    def test_timeout_requires_ssh_to_confirm_process_running(self):
        responsive_probe = {"status": "responsive", "tcp_connected": True}
        with tempfile.TemporaryDirectory() as directory:
            detector, connection, session = self.create_detector(
                directory,
                [responsive_probe, responsive_probe],
                process_status="UNKNOWN",
            )
            connection.last_recv_timed_out = True

            detector.detect_defect(None, Mock(), session)

            [report] = self.read_reports(directory)
            self.assertEqual(report["defect_type"], "INDETERMINATE")
            self.assertEqual(report["status"], "indéterminé")

    def test_timeout_classification_is_preserved_when_precheck_is_unknown(self):
        responsive_probe = {"status": "responsive", "tcp_connected": True}
        with tempfile.TemporaryDirectory() as directory:
            detector, connection, session = self.create_detector(
                directory,
                [responsive_probe, responsive_probe],
                process_status="RUNNING",
                process_status_before="UNKNOWN",
            )
            connection.last_recv_timed_out = True

            detector.detect_defect(None, Mock(), session)

            [report] = self.read_reports(directory)
            self.assertEqual(report["defect_type"], "TIMEOUT")

    def test_repeated_refusals_suspect_crash_without_confirming_it(self):
        refused_probe = {"status": "connection_refused", "tcp_connected": False}
        with tempfile.TemporaryDirectory() as directory:
            detector, _, session = self.create_detector(
                directory, [refused_probe, refused_probe], process_status="UNKNOWN"
            )

            detector.detect_defect(None, Mock(), session)

            [report] = self.read_reports(directory)
            self.assertEqual(report["defect_type"], "CRASH")
            self.assertEqual(report["status"], "suspecté")
            self.assertEqual(report["verification"]["process_status"], "UNKNOWN")

    def test_crash_is_confirmed_only_when_ssh_reports_stopped(self):
        refused_probe = {"status": "connection_refused", "tcp_connected": False}
        with tempfile.TemporaryDirectory() as directory:
            detector, _, session = self.create_detector(
                directory, [refused_probe, refused_probe], process_status="STOPPED"
            )

            detector.detect_defect(None, Mock(), session)

            [report] = self.read_reports(directory)
            self.assertEqual(report["defect_type"], "CRASH")
            self.assertEqual(report["status"], "confirmé")
            self.assertEqual(report["verification"]["process_status"], "STOPPED")

    def test_connect_timeouts_confirm_crash_after_running_to_stopped_transition(self):
        timeout_probe = {"status": "connect_timeout", "tcp_connected": False}
        with tempfile.TemporaryDirectory() as directory:
            detector, _, session = self.create_detector(
                directory,
                [timeout_probe, timeout_probe],
                process_status="STOPPED",
                process_status_before="RUNNING",
            )

            detector.detect_defect(None, Mock(), session)

            [report] = self.read_reports(directory)
            self.assertEqual(report["defect_type"], "CRASH")
            self.assertEqual(report["status"], "confirmé")
            self.assertEqual(
                report["verification"]["process_status_before"],
                "RUNNING",
            )
            self.assertEqual(report["verification"]["process_status"], "STOPPED")

    def test_connect_timeouts_with_running_process_are_indeterminate(self):
        timeout_probe = {"status": "connect_timeout", "tcp_connected": False}
        with tempfile.TemporaryDirectory() as directory:
            detector, _, session = self.create_detector(
                directory, [timeout_probe, timeout_probe]
            )

            detector.detect_defect(None, Mock(), session)

            [report] = self.read_reports(directory)
            self.assertEqual(report["defect_type"], "INDETERMINATE")
            self.assertEqual(report["status"], "indéterminé")

    def test_connect_timeouts_with_unknown_process_are_indeterminate(self):
        timeout_probe = {"status": "connect_timeout", "tcp_connected": False}
        with tempfile.TemporaryDirectory() as directory:
            detector, _, session = self.create_detector(
                directory,
                [timeout_probe, timeout_probe],
                process_status="UNKNOWN",
            )

            detector.detect_defect(None, Mock(), session)

            [report] = self.read_reports(directory)
            self.assertEqual(report["defect_type"], "INDETERMINATE")
            self.assertEqual(report["status"], "indéterminé")

    def test_process_stopped_before_mutation_is_not_attributed_as_crash(self):
        refused_probe = {"status": "connection_refused", "tcp_connected": False}
        with tempfile.TemporaryDirectory() as directory:
            detector, _, session = self.create_detector(
                directory,
                [refused_probe, refused_probe],
                process_status="STOPPED",
                process_status_before="STOPPED",
            )

            detector.detect_defect(None, Mock(), session)

            [report] = self.read_reports(directory)
            self.assertEqual(report["defect_type"], "INDETERMINATE")
            self.assertEqual(report["status"], "indéterminé")
            self.assertIn(
                "déjà STOPPED",
                report["description"],
            )

    def test_missing_case_identity_is_reported_as_unknown_attribution(self):
        timeout_probe = {"status": "connect_timeout", "tcp_connected": False}
        with tempfile.TemporaryDirectory() as directory:
            detector, _, session = self.create_detector(
                directory,
                [timeout_probe, timeout_probe],
                process_status="STOPPED",
            )
            session.total_mutant_index = None
            session.current_test_case_name = None

            detector.detect_defect(None, Mock(), session)

            [report] = self.read_reports(directory)
            self.assertEqual(report["defect_type"], "CRASH")
            self.assertEqual(report["status"], "suspecté")
            self.assertIsNone(report["test_case"]["number"])
            self.assertIsNone(report["test_case"]["name"])
            self.assertIsNone(report["sent_data"])
            self.assertEqual(report["attribution"]["status"], "unknown")
            self.assertEqual(
                base64.b64decode(
                    report["attribution"]["candidate_sent_data"]["data"]
                ),
                b"LOGIN|mutated|value\n",
            )

    def test_running_process_with_refused_tcp_is_indeterminate(self):
        refused_probe = {"status": "connection_refused", "tcp_connected": False}
        with tempfile.TemporaryDirectory() as directory:
            detector, _, session = self.create_detector(
                directory, [refused_probe, refused_probe], process_status="RUNNING"
            )

            detector.detect_defect(None, Mock(), session)

            [report] = self.read_reports(directory)
            self.assertEqual(report["defect_type"], "INDETERMINATE")
            self.assertEqual(report["status"], "indéterminé")
            self.assertEqual(report["verification"]["process_status"], "RUNNING")

    def test_failed_reconnect_marks_previous_case_as_unknown_candidate(self):
        refused_probe = {"status": "connection_refused", "tcp_connected": False}
        with tempfile.TemporaryDirectory() as directory:
            detector, connection, session = self.create_detector(
                directory, [refused_probe, refused_probe], process_status="STOPPED"
            )
            session.last_recv = b"LOGIN|OK\n"
            detector.detect_defect(None, Mock(), session)

            connection.last_send_attempted = None
            connection.last_send_succeeded = False
            session.total_mutant_index = 43
            session.current_test_case_name = "next test case"
            detector.detect_defect(None, Mock(), session)

            [report] = self.read_reports(directory)
            self.assertEqual(report["defect_type"], "CRASH")
            self.assertEqual(report["status"], "suspecté")
            self.assertEqual(report["test_case"]["number"], None)
            self.assertEqual(report["test_case"]["name"], None)
            self.assertEqual(report["sent_data"], None)
            self.assertEqual(report["attribution"]["status"], "unknown")
            self.assertEqual(
                report["attribution"]["candidate_test_case"]["number"],
                42,
            )
            self.assertEqual(
                base64.b64decode(
                    report["attribution"]["candidate_sent_data"]["data"]
                ),
                b"LOGIN|mutated|value\n",
            )

    def test_multiple_mutations_attribute_crash_to_current_sent_payload(self):
        timeout_probe = {"status": "connect_timeout", "tcp_connected": False}
        with tempfile.TemporaryDirectory() as directory:
            detector, connection, session = self.create_detector(
                directory,
                [timeout_probe, timeout_probe],
                process_status="STOPPED",
            )
            session.last_recv = b"LOGIN|OK\n"
            detector.detect_defect(None, Mock(), session)

            second_payload = b"LOGIN|second-mutation|value\n"
            connection.last_send_attempted = second_payload
            connection.last_send_succeeded = True
            connection.last_send_data = second_payload
            connection.last_send_complete = True
            connection.last_process_check_before_send = {
                "status": "RUNNING",
                "command": "mocked SSH process check before send",
                "reason": "mocked pre-send process status",
                "output": "mocked pre-send pgrep output",
            }
            connection.last_recv_timed_out = False
            session.last_send = second_payload
            session.last_recv = b""
            session.total_mutant_index = 43
            session.current_test_case_name = "LOGIN:[LOGIN.username:42]"

            detector.detect_defect(None, Mock(), session)

            [report] = self.read_reports(directory)
            self.assertEqual(report["test_case"]["number"], 43)
            self.assertEqual(
                base64.b64decode(report["sent_data"]["data"]),
                second_payload,
            )

    def test_partial_send_reports_only_bytes_accepted_by_socket(self):
        timeout_probe = {"status": "connect_timeout", "tcp_connected": False}
        with tempfile.TemporaryDirectory() as directory:
            detector, connection, session = self.create_detector(
                directory,
                [timeout_probe, timeout_probe],
                process_status="STOPPED",
            )
            connection.last_send_data = b"LOGIN|"
            connection.last_send_complete = False
            session.last_send = b"LOGIN|mutated|value\n"

            detector.detect_defect(None, Mock(), session)

            [report] = self.read_reports(directory)
            self.assertEqual(report["defect_type"], "CRASH")
            self.assertEqual(report["status"], "suspecté")
            self.assertFalse(report["verification"]["send_complete"])
            self.assertEqual(
                base64.b64decode(report["sent_data"]["data"]),
                b"LOGIN|",
            )

    def test_failed_send_invalidates_previous_case_as_reconnect_candidate(self):
        refused_probe = {"status": "connection_refused", "tcp_connected": False}
        with tempfile.TemporaryDirectory() as directory:
            detector, connection, session = self.create_detector(
                directory,
                [refused_probe, refused_probe],
                process_status="STOPPED",
            )
            session.last_recv = b"LOGIN|OK\n"
            detector.detect_defect(None, Mock(), session)

            connection.last_send_attempted = b"LOGIN|next-mutation|value\n"
            connection.last_send_succeeded = False
            detector.detect_defect(None, Mock(), session)

            connection.last_send_attempted = None
            detector.detect_defect(None, Mock(), session)

            self.assertEqual(list(Path(directory).glob("*.json")), [])

    def test_network_errors_are_indeterminate(self):
        network_probe = {"status": "network_error", "tcp_connected": False}
        with tempfile.TemporaryDirectory() as directory:
            detector, _, session = self.create_detector(
                directory, [network_probe, network_probe]
            )

            detector.detect_defect(None, Mock(), session)

            [report] = self.read_reports(directory)
            self.assertEqual(report["defect_type"], "INDETERMINATE")
            self.assertEqual(report["status"], "indéterminé")

    def test_fast_empty_mutation_with_responsive_probes_is_not_a_timeout(self):
        responsive_probe = {"status": "responsive", "tcp_connected": True}
        with tempfile.TemporaryDirectory() as directory:
            detector, _, session = self.create_detector(
                directory, [responsive_probe, responsive_probe]
            )

            detector.detect_defect(None, Mock(), session)

            self.assertEqual(list(Path(directory).glob("*.json")), [])

    def test_conflicting_probes_are_indeterminate(self):
        responsive_probe = {"status": "responsive", "tcp_connected": True}
        timeout_probe = {"status": "response_timeout", "tcp_connected": True}
        with tempfile.TemporaryDirectory() as directory:
            detector, connection, session = self.create_detector(
                directory, [responsive_probe, timeout_probe]
            )
            connection.last_recv_timed_out = True

            detector.detect_defect(None, Mock(), session)

            [report] = self.read_reports(directory)
            self.assertEqual(report["defect_type"], "INDETERMINATE")
            self.assertEqual(report["status"], "indéterminé")

    def test_two_refusals_take_precedence_over_mutation_timeout(self):
        refused_probe = {"status": "connection_refused", "tcp_connected": False}
        with tempfile.TemporaryDirectory() as directory:
            detector, connection, session = self.create_detector(
                directory,
                [refused_probe, refused_probe],
                process_status="STOPPED",
            )
            connection.last_recv_timed_out = True

            detector.detect_defect(None, Mock(), session)

            [report] = self.read_reports(directory)
            self.assertEqual(report["defect_type"], "CRASH")
            self.assertEqual(report["status"], "confirmé")

    def test_duplicate_callback_does_not_write_another_report(self):
        refused_probe = {"status": "connection_refused", "tcp_connected": False}
        with tempfile.TemporaryDirectory() as directory:
            detector, connection, session = self.create_detector(
                directory, [refused_probe] * 4, process_status="UNKNOWN"
            )
            connection.last_recv_timed_out = True

            detector.detect_defect(None, Mock(), session)
            detector.detect_defect(None, Mock(), session)

            self.assertEqual(len(self.read_reports(directory)), 1)

    def test_empty_receive_is_timed_out_only_after_receive_deadline(self):
        connection = ObservedTCPSocketConnection("127.0.0.1", 1, recv_timeout=5.0)
        with patch(
            "fuzzer.o3_detection.TCPSocketConnection.recv",
            return_value=b"",
        ), patch("fuzzer.o3_detection.time.monotonic", side_effect=[1.0, 6.0]):
            self.assertEqual(connection.recv(1024), b"")
        self.assertTrue(connection.last_recv_timed_out)

        with patch(
            "fuzzer.o3_detection.TCPSocketConnection.recv",
            return_value=b"",
        ), patch("fuzzer.o3_detection.time.monotonic", side_effect=[1.0, 1.01]):
            self.assertEqual(connection.recv(1024), b"")
        self.assertFalse(connection.last_recv_timed_out)

    def test_send_captures_pre_send_process_state_and_actual_byte_count(self):
        connection = ObservedTCPSocketConnection("127.0.0.1", 1)
        process_check = {
            "status": "RUNNING",
            "command": "mocked SSH check",
            "reason": "process found",
            "output": "321 python3 server.py",
        }
        events = []

        def check_process():
            events.append("process-check")
            return process_check

        O3Detector(
            connection=connection,
            host="192.168.238.10",
            port=9000,
            process_check_function=Mock(side_effect=check_process),
        )

        with patch(
            "fuzzer.o3_detection.TCPSocketConnection.send",
            side_effect=lambda data: events.append("send") or 4,
        ):
            sent = connection.send(b"LOGIN|mutated|value\n")

        self.assertEqual(sent, 4)
        self.assertEqual(events, ["process-check", "send"])
        self.assertEqual(connection.last_process_check_before_send, process_check)
        self.assertEqual(connection.last_send_data, b"LOGI")
        self.assertFalse(connection.last_send_complete)

    def test_refused_control_connection_is_distinguished(self):
        with patch(
            "fuzzer.o3_detection.socket.create_connection",
            side_effect=ConnectionRefusedError(10061, "refused"),
        ):
            result = probe_valid_login("192.168.238.10", 9000)
        self.assertEqual(result["status"], "connection_refused")
        self.assertFalse(result["tcp_connected"])

    def test_ssh_process_check_reports_running(self):
        completed = subprocess.CompletedProcess(
            args="ssh", returncode=0, stdout="321 python3 server.py\n", stderr=""
        )
        with patch("fuzzer.o3_detection.subprocess.run", return_value=completed) as run:
            result = check_server_process()

        self.assertEqual(result["status"], "RUNNING")
        self.assertIn("321 python3 server.py", result["output"])
        command = run.call_args.args[0]
        self.assertEqual(command[0], "ssh")
        self.assertEqual(command[command.index("-i") + 1], str(SSH_PRIVATE_KEY))
        self.assertIn("BatchMode=yes", command)
        self.assertIn(f"ConnectTimeout={SSH_CONNECT_TIMEOUT}", command)
        self.assertEqual(command[-2:], [SSH_TARGET, SSH_PROCESS_COMMAND])
        self.assertEqual(run.call_args.kwargs["timeout"], SSH_COMMAND_TIMEOUT)
        self.assertFalse(run.call_args.kwargs["check"])

    def test_ssh_process_check_reports_stopped_only_for_successful_no_match(self):
        completed = subprocess.CompletedProcess(
            args="ssh", returncode=1, stdout="", stderr=""
        )
        with patch("fuzzer.o3_detection.subprocess.run", return_value=completed):
            result = check_server_process()

        self.assertEqual(result["status"], "STOPPED")
        self.assertEqual(result["output"], "")

    def test_ssh_nonzero_error_is_unknown(self):
        completed = subprocess.CompletedProcess(
            args="ssh", returncode=255, stdout="", stderr="connection failed"
        )
        with patch("fuzzer.o3_detection.subprocess.run", return_value=completed):
            result = check_server_process()

        self.assertEqual(result["status"], "UNKNOWN")
        self.assertIn("connection failed", result["output"])

    def test_ssh_command_error_is_not_interpreted_as_stopped(self):
        completed = subprocess.CompletedProcess(
            args="ssh", returncode=1, stdout="", stderr="pgrep failed"
        )
        with patch("fuzzer.o3_detection.subprocess.run", return_value=completed):
            result = check_server_process()

        self.assertEqual(result["status"], "UNKNOWN")

    def test_ssh_command_timeout_is_unknown(self):
        timeout = subprocess.TimeoutExpired(
            cmd="ssh", timeout=SSH_COMMAND_TIMEOUT, output="partial", stderr="timeout"
        )
        with patch("fuzzer.o3_detection.subprocess.run", side_effect=timeout):
            result = check_server_process()

        self.assertEqual(result["status"], "UNKNOWN")
        self.assertIn("partial", result["output"])
        self.assertIn("timeout", result["output"])

    def test_ssh_execution_error_is_unknown(self):
        with patch(
            "fuzzer.o3_detection.subprocess.run",
            side_effect=FileNotFoundError("ssh executable missing"),
        ):
            result = check_server_process()

        self.assertEqual(result["status"], "UNKNOWN")
        self.assertIn("ssh executable missing", result["reason"])


if __name__ == "__main__":
    unittest.main()
