from collections import Counter

from ssw.constraints import validate_configuration
from ssw.environment import load_evaluation_config


def test_fixed_environment_and_sources(env):
    assert Counter(node.kind for node in env.nodes) == Counter(S=7, D=5, I=8, T=12)
    assert len(env.tasks) == 12 and len(env.edges) == 165
    assert env.width_km == env.height_km == 350
    assert validate_configuration(env, env.initial_state).valid
    assert len(env.parameter_sources) > 0


def test_evaluation_schema_is_explicit_and_has_16_unique_indicators():
    config = load_evaluation_config()
    names = [name for group in config["dimensions"].values() for name in group]
    assert len(names) == len(set(names)) == 16
    assert config["dimensions"]["efficiency"] == ["Tplan", "Texec", "Vrec"]
    assert config["evaluation_schema_version"] == "1.2.0"
