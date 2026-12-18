
import logging

from src.logger import get_logger


def test_get_logger_returns_logger():
    logger = get_logger("test_logger")

    assert isinstance(logger, logging.Logger)
    assert logger.name == "test_logger"


def test_logger_level():
    logger = get_logger("test_logger_level")

    assert logger.level == logging.INFO
