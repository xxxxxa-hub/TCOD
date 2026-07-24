#!/usr/bin/env python3
"""Evaluate an OpenAI-compatible teacher on the full ALFWorld split.

This is a teacher-only reproduction harness for Table 3 of the TCOD paper. It
uses the released TCOD prompt templates and environment helpers, creates one
self-contained user message per turn, and retains at most two prior
observation/action pairs. Results are appended one episode per JSONL line so a
long run can be resumed safely.
"""

import argparse
import asyncio
import importlib.util
import json
import math
import os
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import httpx


SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
UTILS_PATH = (
    REPO_ROOT / "trinity/common/workflows/envs/TCOD/alfworld/utils.py"
)
DEFAULT_DATA_PATH = SCRIPT_DIR / "alfworld_data/test.jsonl"
DEFAULT_MODEL = "qwen/qwen3-30b-a3b-instruct-2507"
PAPER_REFERENCE_SUCCESS_RATE = 0.3957


def _load_alfworld_utils():
    spec = importlib.util.spec_from_file_location("tcod_alfworld_utils", UTILS_PATH)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load TCOD ALFWorld helpers from {UTILS_PATH}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


ALF_UTILS = _load_alfworld_utils()


def resolve_game_path(recorded_path: str, alfworld_root: Path) -> Path:
    """Map a released absolute path to the local json_2.1.1 data tree."""
    source = Path(recorded_path).expanduser()
    if source.is_file():
        return source.resolve()

    root = alfworld_root.expanduser().resolve()
    marker = "json_2.1.1/"
    normalized = recorded_path.replace("\\", "/")
    if marker not in normalized:
        raise FileNotFoundError(
            f"Missing game file {recorded_path!r}; cannot locate {marker!r} in it"
        )
    relative = Path(normalized.split(marker, 1)[1])
    candidate = root / relative if root.name == "json_2.1.1" else root / marker[:-1] / relative
    if not candidate.is_file():
        raise FileNotFoundError(
            f"Resolved ALFWorld game does not exist: {candidate} "
            f"(from {recorded_path!r})"
        )
    return candidate


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    with path.open() as handle:
        for line_number, line in enumerate(handle, 1):
            if line.strip():
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError as error:
                    raise ValueError(f"Invalid JSON at {path}:{line_number}") from error
    return records


def load_completed(path: Path) -> Dict[int, Dict[str, Any]]:
    if not path.exists():
        return {}
    completed: Dict[int, Dict[str, Any]] = {}
    with path.open() as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                print(f"Ignoring incomplete result line {line_number} in {path}", flush=True)
                continue
            # Infrastructure failures must not become benchmark failures. Keep
            # their diagnostic lines, but leave the task pending on resume.
            if "task_index" in record and "error" not in record:
                completed[int(record["task_index"])] = record
    return completed


def build_user_message(
    observation: str,
    info: Dict[str, Any],
    task_description: str,
    history: List[str],
    step_index: int,
) -> str:
    formatted_observation = ALF_UTILS.format_observation(observation)
    admissible_commands = info.get("admissible_commands", [])
    if admissible_commands and isinstance(admissible_commands[0], list):
        admissible_commands = admissible_commands[0]
    admissible = "\n ".join(
        f"'{command}'" for command in admissible_commands if command != "help"
    )

    if not history:
        return ALF_UTILS.ALFWORLD_TEMPLATE_NO_HIS.format(
            current_observation=formatted_observation,
            admissible_actions=admissible,
        )

    bounded_history = history[-ALF_UTILS.HISTORY_LENGTH :]
    return ALF_UTILS.ALFWORLD_TEMPLATE.format(
        task_description=task_description,
        step_count=step_index,
        history_length=len(bounded_history),
        action_history="\n".join(bounded_history),
        current_step=step_index + 1,
        current_observation=formatted_observation,
        admissible_actions=admissible,
    )


async def request_completion(
    client: httpx.AsyncClient,
    args: argparse.Namespace,
    prompt: str,
) -> Tuple[str, Dict[str, Any]]:
    payload: Dict[str, Any] = {
        "model": args.model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": args.temperature,
        "max_tokens": args.max_tokens,
        "top_p": args.top_p,
    }
    # Trinity's `rollout_model.seed` seeds the long-lived vLLM engine once; it
    # is not passed in each turn's rollout_args. A stateless remote API cannot
    # reproduce that RNG stream, and sending 42 on every request would instead
    # reset sampling every turn. Keep per-request seeding as an explicit
    # diagnostic option only.
    if args.seed is not None:
        payload["seed"] = args.seed
    # OpenRouter's WandB route does not declare top_k/min_p support. The paper
    # values (-1 and 0) are neutral, so omitting them preserves the requested
    # distribution while still allowing strict provider-parameter validation.
    if args.send_neutral_sampling_parameters or args.top_k != -1:
        payload["top_k"] = args.top_k
    if args.send_neutral_sampling_parameters or args.min_p != 0.0:
        payload["min_p"] = args.min_p
    if args.provider:
        payload["provider"] = {
            "order": [args.provider],
            "allow_fallbacks": False,
            "require_parameters": True,
        }

    # OpenRouter returns 404 "No endpoints found" when a specifically locked
    # provider is temporarily unavailable. For a validated model/provider pair
    # this is transient routing state, not a missing resource.
    retryable_statuses = {404, 408, 409, 429, 500, 502, 503, 504}
    last_error: Optional[Exception] = None
    for attempt in range(args.max_retries):
        try:
            response = await client.post("/chat/completions", json=payload)
            if response.status_code in retryable_statuses:
                raise httpx.HTTPStatusError(
                    f"retryable HTTP {response.status_code}: {response.text[:500]}",
                    request=response.request,
                    response=response,
                )
            response.raise_for_status()
            body = response.json()
            content = body["choices"][0]["message"].get("content") or ""
            metadata = {
                "response_id": body.get("id"),
                "response_model": body.get("model"),
                "provider": body.get("provider"),
                "usage": body.get("usage", {}),
                "finish_reason": body["choices"][0].get("finish_reason"),
            }
            return content, metadata
        except httpx.HTTPStatusError as error:
            last_error = error
            if error.response.status_code not in retryable_statuses:
                raise RuntimeError(
                    f"non-retryable HTTP {error.response.status_code}: "
                    f"{error.response.text[:1000]}"
                ) from error
            if attempt + 1 == args.max_retries:
                break
            delay = min(args.retry_max_seconds, args.retry_base_seconds * (2**attempt))
            await asyncio.sleep(delay)
        except (httpx.RequestError, KeyError, IndexError, ValueError) as error:
            last_error = error
            if attempt + 1 == args.max_retries:
                break
            delay = min(args.retry_max_seconds, args.retry_base_seconds * (2**attempt))
            await asyncio.sleep(delay)
    raise RuntimeError(
        f"completion failed after {args.max_retries} attempts: {last_error}"
    )


async def evaluate_episode(
    client: httpx.AsyncClient,
    args: argparse.Namespace,
    task_index: int,
    raw_task: Dict[str, Any],
) -> Dict[str, Any]:
    started_at = time.time()
    result: Dict[str, Any] = {
        "task_index": task_index,
        "recorded_game_file": raw_task.get("game_file"),
        "model": args.model,
        "requested_provider": args.provider,
        "temperature": args.temperature,
        "max_tokens": args.max_tokens,
        "top_p": args.top_p,
        "top_k": args.top_k,
        "min_p": args.min_p,
        "seed": args.seed,
        "neutral_sampling_parameters_sent": args.send_neutral_sampling_parameters,
        "max_env_steps": args.max_env_steps,
        "history_length": ALF_UTILS.HISTORY_LENGTH,
        "success": False,
        "rounds": 0,
        "trajectory": [],
    }
    env = None
    try:
        game_file = resolve_game_path(raw_task["game_file"], args.alfworld_root)
        result["game_file"] = str(game_file)
        env = ALF_UTILS._create_alfworld_env(str(game_file))
        observation, info = env.reset()
        task_description = ALF_UTILS._extract_task(observation)
        result["task_description"] = task_description
        history: List[str] = []

        for step_index in range(args.max_env_steps):
            prompt = build_user_message(
                observation, info, task_description, history, step_index
            )
            response_text, response_metadata = await request_completion(
                client, args, prompt
            )
            action = ALF_UTILS.parse_action(response_text)
            formatted_observation = ALF_UTILS.format_observation(observation)
            turn = {
                "step": step_index + 1,
                "prompt": prompt,
                "response": response_text,
                "action": action,
                **response_metadata,
            }
            result["trajectory"].append(turn)
            history.append(
                ALF_UTILS._format_history(formatted_observation, step_index + 1, action)
            )
            observation, reward, done, info = env.step(action)
            turn["env_reward"] = float(reward)
            turn["env_done"] = bool(done)
            result["rounds"] = step_index + 1
            if done:
                # The released TCOD ALFWorld workflows treat `done` as binary success.
                result["success"] = True
                break
    except Exception as error:
        result["error"] = f"{type(error).__name__}: {error}"
    finally:
        if env is not None:
            env.close()
        result["elapsed_seconds"] = time.time() - started_at
    return result


def wilson_interval(successes: int, total: int, z: float = 1.96) -> Tuple[float, float]:
    if total == 0:
        return 0.0, 0.0
    proportion = successes / total
    denominator = 1 + z * z / total
    center = (proportion + z * z / (2 * total)) / denominator
    margin = (
        z
        * math.sqrt(
            proportion * (1 - proportion) / total + z * z / (4 * total * total)
        )
        / denominator
    )
    return center - margin, center + margin


def summarize(records: Iterable[Dict[str, Any]]) -> Dict[str, Any]:
    records = list(records)
    successes = sum(bool(record.get("success")) for record in records)
    errors = sum("error" in record for record in records)
    total = len(records)
    low, high = wilson_interval(successes, total)
    rounds = [int(record.get("rounds", 0)) for record in records]
    return {
        "episodes": total,
        "successes": successes,
        "success_rate": successes / total if total else 0.0,
        "success_rate_percent": 100 * successes / total if total else 0.0,
        "wilson_95_percent": [100 * low, 100 * high],
        "paper_reference_success_rate_percent": 100 * PAPER_REFERENCE_SUCCESS_RATE,
        "difference_from_paper_points": (
            100 * successes / total - 100 * PAPER_REFERENCE_SUCCESS_RATE
            if total
            else None
        ),
        "errors": errors,
        "average_rounds": sum(rounds) / total if total else 0.0,
    }


async def run(args: argparse.Namespace) -> Dict[str, Any]:
    tasks = load_jsonl(args.data_path)
    if args.limit is not None:
        tasks = tasks[: args.limit]
    completed = load_completed(args.output) if args.resume else {}
    selected = [
        (index, task)
        for index, task in enumerate(tasks)
        if index not in completed
    ]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_lock = asyncio.Lock()
    semaphore = asyncio.Semaphore(args.concurrency)
    progress = {"finished": len(completed)}

    headers = {
        "Authorization": f"Bearer {args.api_key}",
        "Content-Type": "application/json",
        "HTTP-Referer": "https://github.com/xxxxxa-hub/TCOD",
        "X-Title": "TCOD teacher reproduction",
    }
    timeout = httpx.Timeout(args.request_timeout_seconds)
    limits = httpx.Limits(
        max_connections=args.concurrency,
        max_keepalive_connections=args.concurrency,
    )

    async with httpx.AsyncClient(
        base_url=args.base_url.rstrip("/"),
        headers=headers,
        timeout=timeout,
        limits=limits,
    ) as client:

        async def evaluate_and_store(index: int, task: Dict[str, Any]) -> None:
            async with semaphore:
                record = await evaluate_episode(client, args, index, task)
            async with write_lock:
                with args.output.open("a") as handle:
                    handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                    handle.flush()
                completed[index] = record
                progress["finished"] += 1
                current = summarize(completed.values())
                print(
                    f"[{progress['finished']}/{len(tasks)}] task={index} "
                    f"success={record['success']} rounds={record['rounds']} "
                    f"running_sr={current['success_rate_percent']:.2f}% "
                    f"error={record.get('error', '-')}",
                    flush=True,
                )

        await asyncio.gather(
            *(evaluate_and_store(index, task) for index, task in selected)
        )

    relevant = [completed[index] for index in range(len(tasks)) if index in completed]
    summary = summarize(relevant)
    summary.update(
        {
            "data_path": str(args.data_path),
            "alfworld_root": str(args.alfworld_root),
            "output": str(args.output),
            "model": args.model,
            "provider": args.provider,
            "base_url": args.base_url,
            "temperature": args.temperature,
            "max_tokens": args.max_tokens,
            "top_p": args.top_p,
            "top_k": args.top_k,
            "min_p": args.min_p,
            "seed": args.seed,
            "neutral_sampling_parameters_sent": args.send_neutral_sampling_parameters,
            "max_env_steps": args.max_env_steps,
            "history_length": ALF_UTILS.HISTORY_LENGTH,
            "concurrency": args.concurrency,
        }
    )
    summary_path = args.output.with_suffix(args.output.suffix + ".summary.json")
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-path", type=Path, default=DEFAULT_DATA_PATH)
    parser.add_argument(
        "--alfworld-root",
        type=Path,
        default=os.environ.get("ALFWORLD_DATA_ROOT"),
        required="ALFWORLD_DATA_ROOT" not in os.environ,
        help="Path to json_2.1.1 or its parent (env: ALFWORLD_DATA_ROOT)",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--base-url", default="https://openrouter.ai/api/v1")
    parser.add_argument("--api-key-env", default="OPENROUTER_API_KEY")
    parser.add_argument("--provider", default="WandB")
    parser.add_argument("--temperature", type=float, default=0.4)
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--top-k", type=int, default=-1)
    parser.add_argument("--min-p", type=float, default=0.0)
    parser.add_argument(
        "--send-neutral-sampling-parameters",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Send top_k=-1/min_p=0 explicitly (required for local vLLM)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Optional per-request seed; omit for the paper-comparable remote run",
    )
    parser.add_argument("--max-env-steps", type=int, default=30)
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--request-timeout-seconds", type=float, default=180.0)
    parser.add_argument("--max-retries", type=int, default=8)
    parser.add_argument("--retry-base-seconds", type=float, default=1.0)
    parser.add_argument("--retry-max-seconds", type=float, default=30.0)
    args = parser.parse_args()
    args.data_path = args.data_path.expanduser().resolve()
    args.alfworld_root = args.alfworld_root.expanduser().resolve()
    args.output = args.output.expanduser().resolve()
    args.api_key = os.environ.get(args.api_key_env)
    if not args.api_key:
        parser.error(f"environment variable {args.api_key_env} is not set")
    if args.concurrency < 1:
        parser.error("--concurrency must be positive")
    return args


if __name__ == "__main__":
    asyncio.run(run(parse_args()))
