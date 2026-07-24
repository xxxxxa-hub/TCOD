import importlib.util
import json
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[2]
WORKFLOW_ROOT = ROOT / "trinity/common/workflows/envs/TCOD"
CONFIG_ROOT = ROOT / "TCOD_examples"


def _load_script(path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _workflow_paths():
    for environment in ("alfworld", "scienceworld", "webshop"):
        for filename in ("OPD_workflow.py", "TCOD_b2f_workflow.py", "TCOD_f2b_workflow.py"):
            yield environment, WORKFLOW_ROOT / environment / filename


def test_each_turn_uses_a_self_contained_prompt():
    for environment, path in _workflow_paths():
        source = path.read_text()
        expected_turn_loops = 2 if path.name == "TCOD_b2f_workflow.py" else 1
        assert "memory = memory +" not in source, path
        assert 'memory.append({"role": "assistant"' not in source, path
        assert source.count("memory = self.format_messages() +") == expected_turn_loops, path
        assert source.count("if not history:") == expected_turn_loops, path
        assert "if len(history) < HISTORY_LENGTH:" not in source, path
        assert source.count('response.truncate_status == "prompt_truncated"') == (
            expected_turn_loops
        ), (environment, path)


def test_scienceworld_role_is_in_each_user_template():
    source = (WORKFLOW_ROOT / "scienceworld/utils.py").read_text()
    assert source.count(
        "You are an expert agent operating in the ScienceWorld text environment."
    ) >= 2


def test_webshop_metrics_separate_terminal_success_and_score():
    for filename, expected_count in (
        ("OPD_workflow.py", 1),
        ("TCOD_f2b_workflow.py", 1),
        ("TCOD_b2f_workflow.py", 2),
    ):
        source = (WORKFLOW_ROOT / "webshop" / filename).read_text()
        assert source.count('["env_terminal"]') == expected_count
        assert source.count('["env_success"]') == expected_count
        assert source.count('["env_score"]') == expected_count


def test_webshop_b2f_requires_expert_actions():
    source = (WORKFLOW_ROOT / "webshop/TCOD_b2f_workflow.py").read_text()
    assert "TCOD-B2F WebShop training requires a non-empty 'actions' list" in source


def test_alfworld_b2f_requires_expert_actions():
    source = (WORKFLOW_ROOT / "alfworld/TCOD_b2f_workflow.py").read_text()
    assert "TCOD-B2F ALFWorld training requires a non-empty 'actions' list" in source


def test_method_configs_share_model_and_precision_settings():
    expected_students = {
        "alfworld": "Qwen/Qwen2.5-3B-Instruct",
        "scienceworld": "Qwen/Qwen3-1.7B",
        "webshop": "Qwen/Qwen3-1.7B",
    }
    for environment, expected_student in expected_students.items():
        for filename in ("opd.yaml", "tcod_b2f.yaml", "tcod_f2b.yaml"):
            source = (CONFIG_ROOT / environment / filename).read_text()
            assert (
                f"model_path: ${{oc.env:TCOD_STUDENT_MODEL,{expected_student}}}" in source
            )
            assert "model_path: ${oc.env:TCOD_TEACHER_MODEL,/path/to/teacher}" in source
            assert source.count("enable_thinking: false") == 2
            assert "model_dtype: fp32" in source
            assert "loss_agg_mode:" not in source


def test_scienceworld_builder_uses_target_key():
    source = (CONFIG_ROOT / "scienceworld/get_sciworld_data.py").read_text()
    assert '"targe"' not in source
    assert source.count('"target": ""') == 2


def test_alfworld_builder_accepts_parent_or_dataset_root(tmp_path):
    module = _load_script(CONFIG_ROOT / "alfworld/get_alfworld_data.py")
    dataset_root = tmp_path / "alfworld/json_2.1.1"
    train_game = dataset_root / "train/task/trial/game.tw-pddl"
    test_game = dataset_root / "valid_seen/task/trial/game.tw-pddl"
    train_game.parent.mkdir(parents=True)
    test_game.parent.mkdir(parents=True)
    train_game.write_text("")
    test_game.write_text("")

    for index, input_root in enumerate((dataset_root.parent, dataset_root)):
        output_dir = tmp_path / f"output-{index}"
        module.create_dataset_files(input_root, output_dir)
        train_item = json.loads((output_dir / "train.jsonl").read_text())
        test_item = json.loads((output_dir / "test.jsonl").read_text())
        assert train_item["game_file"] == str(train_game)
        assert test_item["game_file"] == str(test_game)


def test_teacher_evaluator_matches_table3_protocol(tmp_path):
    module = _load_script(CONFIG_ROOT / "alfworld/evaluate_teacher_openai.py")
    dataset_root = tmp_path / "alfworld/json_2.1.1"
    game = dataset_root / "valid_seen/task/trial/game.tw-pddl"
    game.parent.mkdir(parents=True)
    game.write_text("")

    released_path = "/nas/wjq/alfworld/json_2.1.1/valid_seen/task/trial/game.tw-pddl"
    assert module.resolve_game_path(released_path, dataset_root) == game
    assert module.DEFAULT_MODEL == "qwen/qwen3-30b-a3b-instruct-2507"
    assert module.PAPER_REFERENCE_SUCCESS_RATE == pytest.approx(0.3957)

    source = (CONFIG_ROOT / "alfworld/evaluate_teacher_openai.py").read_text()
    assert 'default=0.4' in source
    assert 'default=4096' in source
    assert 'default=1.0' in source
    assert 'default=-1' in source
    assert 'default=30' in source
    assert 'default=None' in source
    assert 'if args.seed is not None:' in source
    assert 'args.send_neutral_sampling_parameters or args.top_k != -1' in source

    output = tmp_path / "results.jsonl"
    output.write_text(
        json.dumps({"task_index": 0, "error": "temporary provider outage"})
        + "\n"
        + json.dumps({"task_index": 1, "success": True})
        + "\n"
    )
    assert module.load_completed(output) == {
        1: {"task_index": 1, "success": True}
    }

    local_launcher = (
        CONFIG_ROOT / "alfworld/run_qwen3_30b_teacher_eval_local.sh"
    ).read_text()
    assert "--provider \"\"" in local_launcher
    assert "--send-neutral-sampling-parameters" in local_launcher
    assert "--max-tokens 4096" in local_launcher


def test_all_paper_runs_use_250_updates():
    for environment in ("alfworld", "scienceworld", "webshop"):
        for filename in ("opd.yaml", "tcod_b2f.yaml", "tcod_f2b.yaml"):
            source = (CONFIG_ROOT / environment / filename).read_text()
            buffer_block = source.split("buffer:", 1)[1].split("\nexplorer:", 1)[0]
            trainer_block = source.split("trainer:", 1)[1].split("\nmonitor:", 1)[0]
            assert "\n  total_steps: 250" in buffer_block
            assert "\n  total_steps: 250" in trainer_block
            assert "\n  save_interval: 250" in trainer_block


def test_webshop_builder_attaches_and_validates_expert_actions(tmp_path):
    module = _load_script(CONFIG_ROOT / "webshop/get_webshop_data.py")
    experts = tmp_path / "experts.jsonl"
    experts.write_text(json.dumps({"task_id": 0, "actions": ["search[item]"]}) + "\n")

    output_dir = tmp_path / "webshop"
    module.create_dataset_files(
        output_dir,
        train_size=1,
        test_size=1,
        expert_trajectories_path=experts,
    )
    train_item = json.loads((output_dir / "train.jsonl").read_text())
    assert train_item["actions"] == ["search[item]"]

    with pytest.raises(ValueError, match="missing for 1 training tasks"):
        module.create_dataset_files(
            tmp_path / "incomplete",
            train_size=2,
            test_size=0,
            expert_trajectories_path=experts,
        )
