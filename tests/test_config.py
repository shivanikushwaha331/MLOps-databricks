
from src.config import (
    RANDOM_STATE,
    TEST_SIZE,
    TARGET_COLUMN,
    ID_COLUMN,
    MODEL_NAME,
)


def test_project_configuration():
    assert RANDOM_STATE == 42
    assert TEST_SIZE == 0.2
    assert TARGET_COLUMN == "Churn"
    assert ID_COLUMN == "customerID"
    assert MODEL_NAME != ""
