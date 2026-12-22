import pytest

from ssw.constraints import path_delay_s
from ssw.paths import enumerate_task_paths


def test_only_four_relations_and_complete_small_catalog(env):
    assert {edge.relation for edge in env.edges} == {"TS", "SD", "DI", "IT"}
    assert [len(enumerate_task_paths(env, task.task_id)) for task in env.tasks] == [
        11, 29, 27, 27, 27, 27, 37, 31, 36, 27, 41, 46]


@pytest.mark.parametrize("task_id", [f"T{i:02d}" for i in range(1, 13)])
def test_initial_path_present_and_before_deadline(env, task_id):
    old = env.initial_state.assignment_map()[task_id]
    assert old in enumerate_task_paths(env, task_id)
    assert path_delay_s(env, old) <= env.task_map()[task_id].deadline_s
