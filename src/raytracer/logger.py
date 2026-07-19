"""Centralized logging configuration for the raytracer package."""

from datetime import datetime, timezone
import json
import logging
import sys

LOGGER_NAME = "raytracer"
DEFAULT_FORMAT = "%(levelname)s [%(name)s]: %(message)s"


class JSONFormatter(logging.Formatter):
    """Structured JSON log formatter.

    Each log record is emitted as a single JSON line with keys:
    ``timestamp``, ``level``, ``logger``, ``message``, plus any
    extra fields passed via the ``extra`` parameter.
    """

    def format(self, record: logging.LogRecord) -> str:
        """Format the log record as a JSON string.

        Parameters
        ----------
        record : logging.LogRecord
            The log record to format.

        Returns
        -------
        str
            A single-line JSON string.
        """
        log_entry: dict = {
            "timestamp": datetime.fromtimestamp(record.created, tz=timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }

        # Include extra fields that aren't standard LogRecord attributes
        standard_keys = logging.LogRecord("", 0, "", 0, "", (), None).__dict__.keys()
        for key, value in record.__dict__.items():
            if key not in standard_keys and key not in ("message", "msg", "args"):
                log_entry[key] = value

        return json.dumps(log_entry, default=str)


def setup_logging(
    name: str = LOGGER_NAME,
    level: int = logging.INFO,
    is_json: bool = False,
) -> logging.Logger:
    """Configure the root raytracer logger.

    Call this once at application startup (e.g. in CLI or script entry points).
    Library modules should use ``logging.getLogger(__name__)`` directly.

    Parameters
    ----------
    name : str
        Name of the logger to configure.
    level : int
        Logging level (e.g. logging.DEBUG, logging.INFO).
    is_json : bool
        If True, use structured JSON output. Otherwise, use plain text.

    Returns
    -------
    logging.Logger
        The configured logger instance.
    """
    logger = logging.getLogger(name)
    logger.setLevel(level)

    if not logger.handlers:
        handler = logging.StreamHandler(stream=sys.stderr)
        if is_json:
            handler.setFormatter(fmt=JSONFormatter())
        else:
            handler.setFormatter(fmt=logging.Formatter(fmt=DEFAULT_FORMAT))
        logger.addHandler(handler)

    return logger
