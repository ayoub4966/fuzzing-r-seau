"""A small TCP client used only by the standalone AI fuzzing mode."""

import math
import socket
import time
from dataclasses import dataclass
from typing import Optional

# Windows needs about 2.05 s to report a refused TCP connection (it retries the
# SYN), as measured on a closed port. A shorter delay turns every refusal into
# "connect_timeout" and hides a stopped server, so the default keeps a margin.
DEFAULT_CONNECT_TIMEOUT = 4.0

# The peer dropped an established connection: distinct from a routing failure.
_PEER_DISCONNECT_ERRORS = (
    ConnectionResetError,
    ConnectionAbortedError,
    BrokenPipeError,
)


@dataclass(frozen=True)
class NetworkExchange:
    """Observable result of one payload exchange with a TCP target."""

    status: str
    payload: bytes
    response: bytes
    connected: bool
    duration_seconds: float
    bytes_sent: int
    error: Optional[str] = None


class NetworkClient:
    """Send one payload per TCP connection and preserve transport outcomes."""

    def __init__(
        self,
        host: str = "192.168.238.10",
        port: int = 9000,
        connect_timeout: float = DEFAULT_CONNECT_TIMEOUT,
        send_timeout: float = 5.0,
        receive_timeout: float = 5.0,
        max_response_bytes: int = 4096,
    ) -> None:
        if not isinstance(host, str) or not host:
            raise ValueError("host must be a non-empty string.")
        if isinstance(port, bool) or not isinstance(port, int) or not 1 <= port <= 65535:
            raise ValueError("port must be an integer between 1 and 65535.")
        self._validate_timeout(connect_timeout, "connect_timeout")
        self._validate_timeout(send_timeout, "send_timeout")
        self._validate_timeout(receive_timeout, "receive_timeout")
        if (
            isinstance(max_response_bytes, bool)
            or not isinstance(max_response_bytes, int)
            or max_response_bytes <= 0
        ):
            raise ValueError("max_response_bytes must be a positive integer.")

        self.host = host
        self.port = port
        self.connect_timeout = float(connect_timeout)
        self.send_timeout = float(send_timeout)
        self.receive_timeout = float(receive_timeout)
        self.max_response_bytes = max_response_bytes

    @staticmethod
    def _validate_timeout(value: float, name: str) -> None:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError("{} must be a positive finite number.".format(name))
        if not math.isfinite(float(value)) or value <= 0:
            raise ValueError("{} must be a positive finite number.".format(name))

    def _result(
        self,
        status: str,
        payload: bytes,
        response: bytes,
        connected: bool,
        started_at: float,
        bytes_sent: int,
        error: Optional[BaseException] = None,
    ) -> NetworkExchange:
        return NetworkExchange(
            status=status,
            payload=payload,
            response=response,
            connected=connected,
            duration_seconds=round(time.monotonic() - started_at, 6),
            bytes_sent=bytes_sent,
            error=None if error is None else str(error),
        )

    def exchange(self, payload: bytes) -> NetworkExchange:
        """Transmit a bytes payload and return response or explicit error state."""
        if not isinstance(payload, bytes):
            raise TypeError("payload must be bytes.")

        started_at = time.monotonic()
        try:
            connection = socket.create_connection(
                (self.host, self.port),
                timeout=self.connect_timeout,
            )
        except ConnectionRefusedError as error:
            return self._result(
                "connection_refused", payload, b"", False, started_at, 0, error
            )
        except TimeoutError as error:
            return self._result(
                "connect_timeout", payload, b"", False, started_at, 0, error
            )
        except OSError as error:
            return self._result(
                "network_error", payload, b"", False, started_at, 0, error
            )

        bytes_sent = 0
        with connection:
            connection.settimeout(self.send_timeout)
            remaining = memoryview(payload)
            try:
                while remaining:
                    sent = connection.send(remaining)
                    if sent == 0:
                        return self._result(
                            "connection_closed",
                            payload,
                            b"",
                            True,
                            started_at,
                            bytes_sent,
                        )
                    bytes_sent += sent
                    remaining = remaining[sent:]
            except TimeoutError as error:
                return self._result(
                    "send_timeout",
                    payload,
                    b"",
                    True,
                    started_at,
                    bytes_sent,
                    error,
                )
            except _PEER_DISCONNECT_ERRORS as error:
                return self._result(
                    "connection_reset",
                    payload,
                    b"",
                    True,
                    started_at,
                    bytes_sent,
                    error,
                )
            except OSError as error:
                return self._result(
                    "network_error",
                    payload,
                    b"",
                    True,
                    started_at,
                    bytes_sent,
                    error,
                )

            connection.settimeout(self.receive_timeout)
            try:
                response = connection.recv(self.max_response_bytes)
            except TimeoutError as error:
                return self._result(
                    "response_timeout",
                    payload,
                    b"",
                    True,
                    started_at,
                    bytes_sent,
                    error,
                )
            except _PEER_DISCONNECT_ERRORS as error:
                return self._result(
                    "connection_reset",
                    payload,
                    b"",
                    True,
                    started_at,
                    bytes_sent,
                    error,
                )
            except OSError as error:
                return self._result(
                    "network_error",
                    payload,
                    b"",
                    True,
                    started_at,
                    bytes_sent,
                    error,
                )

        status = "response" if response else "connection_closed"
        return self._result(
            status,
            payload,
            response,
            True,
            started_at,
            bytes_sent,
        )
