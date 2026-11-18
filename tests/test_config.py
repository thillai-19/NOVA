from nova.core.config import settings


def test_app_name():
    assert settings.app_name == "NOVA"


def test_environment():
    assert settings.environment in [
        "development",
        "production",
        "testing",
    ]


def test_llm_provider():
    assert settings.llm_provider in [
        "ollama",
        "cloud",
    ]


def test_llm_model():
    assert isinstance(settings.llm_model, str)
    assert len(settings.llm_model) > 0
