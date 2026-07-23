"""
We use this script to create the huggingface format dataset files for the webshop dataset.
"""
import argparse
import json
import os


def _load_expert_trajectories(path):
    trajectories = {}
    with open(path, encoding="utf-8") as f:
        for line_number, line in enumerate(f, start=1):
            if not line.strip():
                continue
            item = json.loads(line)
            task_id = int(item["task_id"])
            actions = item.get("actions")
            if not isinstance(actions, list) or not actions:
                raise ValueError(
                    f"{path}:{line_number} must contain a non-empty 'actions' list"
                )
            if task_id in trajectories:
                raise ValueError(f"Duplicate task_id {task_id} in {path}")
            trajectories[task_id] = actions
    return trajectories


def create_dataset_files(
    output_dir,
    train_size=4096,
    test_size=100,
    expert_trajectories_path=None,
):
    # make the output directory
    os.makedirs(output_dir, exist_ok=True)

    # for webshop dataset, we just need the session id as the task id
    expert_trajectories = (
        _load_expert_trajectories(expert_trajectories_path)
        if expert_trajectories_path
        else {}
    )

    all_data = []
    for task_id in range(train_size + test_size):
        item = {"task_id": task_id, "target": ""}
        if task_id in expert_trajectories:
            item["actions"] = expert_trajectories[task_id]
        all_data.append(item)

    # split the train and test data
    train_data = all_data[:train_size]
    test_data = all_data[train_size : train_size + test_size]

    if expert_trajectories_path:
        missing = [item["task_id"] for item in train_data if "actions" not in item]
        if missing:
            preview = ", ".join(str(task_id) for task_id in missing[:10])
            raise ValueError(
                f"Expert trajectories are missing for {len(missing)} training tasks "
                f"(first missing task ids: {preview}). TCOD-B2F requires one successful "
                "expert action sequence per training task."
            )

    # create dataset_dict
    dataset_dict = {"train": train_data, "test": test_data}

    for split, data in dataset_dict.items():
        output_file = os.path.join(output_dir, f"{split}.jsonl")
        with open(output_file, "w") as f:
            for item in data:
                f.write(json.dumps(item) + "\n")

    # create dataset_dict.json
    dataset_info = {
        "citation": "",
        "description": "Custom dataset",
        "splits": {
            "train": {"name": "train", "num_examples": len(train_data)},
            "test": {"name": "test", "num_examples": len(test_data)},
        },
    }

    with open(os.path.join(output_dir, "dataset_dict.json"), "w") as f:
        json.dump(dataset_info, f, indent=2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--train-size", type=int, default=4096)
    parser.add_argument("--test-size", type=int, default=100)
    parser.add_argument(
        "--expert-trajectories",
        default=None,
        help="Optional JSONL with task_id and a non-empty successful actions list for B2F.",
    )
    args = parser.parse_args()

    current_file_dir = os.path.dirname(os.path.abspath(__file__))
    output_dir = args.output_dir or f"{current_file_dir}/webshop_data"
    create_dataset_files(
        output_dir,
        train_size=args.train_size,
        test_size=args.test_size,
        expert_trajectories_path=args.expert_trajectories,
    )
