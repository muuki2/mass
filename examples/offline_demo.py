"""Run the full MASS loop without Tinker, without a network and without cost.

A scripted policy plays the model in all roles (see ``mass.testing``). The
demo shows the steps of the method and the files that a run leaves. It does
not show that a model improves: the "trained" model of the demo is the same
script with a higher score.

    python examples/offline_demo.py
    python examples/offline_demo.py --out runs/demo --generations 2
    python examples/offline_demo.py --model Qwen/Qwen3.8-27B --send-reasoning

If the folder of ``--out`` has a run, the demo continues that run. ``--model``
selects the model that the script plays. The demo then uses the real renderer
and the real tokenizer of that model, which need no download.

The script writes reasoning in each turn, as a model with reasoning does. With
``--send-reasoning``, the model gets its earlier reasoning back in each request
(``model.send_reasoning``). Compare the training plan of the two runs: with the
option, each conversation trains as one sequence.

The demo does these steps:

1. Algorithm 2: it searches a workflow for each training task.
2. Algorithm 3: it runs each task with its workflow, ranks the runs with a
   Bradley-Terry model, and makes the training windows.
3. It "trains" on a fake Tinker service and selects the checkpoint with the
   lowest validation loss.
4. It evaluates each model with the bare task prompt.
"""

from __future__ import annotations

import argparse
import json
import logging
import tempfile
from pathlib import Path

import tinker
import yaml

from mass import MassRun, ModelSpec, SamplingBudget, TinkerModel, evaluate_run, load_config
from mass.testing import BASE_MODEL, MODELS, FakeServiceClient, PolicySamplingClient, team_policy

TASKS = [
    {"task_id": "finance", "prompt": "Backtest a trading signal and report its score."},
    {"task_id": "robotics", "prompt": "Plan a path on a grid map and report its score."},
    {"task_id": "pharmacy", "prompt": "Fit a dose-response curve.", "split": "test"},
]


def scripted_model(spec: ModelSpec, budget: SamplingBudget) -> TinkerModel:
    """Make a model that samples from a script. A checkpoint gets the better script."""
    trained = spec.model.startswith("tinker://")
    team = team_policy(bonus=5 if trained else 0, workers_think=True)
    alone = team_policy(delegate=False, workers_think=True)

    def policy(prompt: str, params: tinker.SamplingParams) -> str:
        # The base model delegates only if the directive tells it to. The trained model
        # delegates with the bare prompt too.
        orchestrator = "You are a coding agent." in prompt
        directed = "Execution requirements for the agent team" in prompt
        if orchestrator and not directed and not trained:
            return alone(prompt, params)
        return team(prompt, params)

    client = PolicySamplingClient(policy, spec.base_model or spec.model)
    return TinkerModel(spec, budget=budget, sampling_client=client)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out", type=Path, help="The run folder. The default is temporary.")
    parser.add_argument("--generations", type=int, default=2, help="The number of MASS cycles.")
    parser.add_argument(
        "--model", choices=MODELS, default=BASE_MODEL, help="The model that the script plays."
    )
    parser.add_argument(
        "--send-reasoning",
        action="store_true",
        help="Send the reasoning of the earlier turns back to the model.",
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.ERROR)

    # A folder that has a run continues that run. The demo removes no files.
    out = args.out or Path(tempfile.mkdtemp(prefix="mass-demo-"))
    out.mkdir(parents=True, exist_ok=True)
    (out / "tasks.yaml").write_text(yaml.safe_dump({"tasks": TASKS}), encoding="utf-8")
    config = {
        "run_dir": str(out / "run"),
        "tasks": str(out / "tasks.yaml"),
        "model": {"model": args.model, "send_reasoning": args.send_reasoning},
        "generations": args.generations,
        "max_concurrency": 4,
        "search": {"iterations": 3},
        "collect": {"candidates": 6, "selected": 4},
        "sft": {"max_train_tokens": 10_000_000, "steps": 12, "eval_every": 4},
        "external": {"rollouts": 2, "seeds": [42]},
    }
    (out / "config.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")

    run = MassRun(
        load_config(out / "config.yaml"),
        service_client=FakeServiceClient(),
        model_factory=scripted_model,
    )
    models = run.run()

    for generation in range(run.completed_generations):
        summary = json.loads((run.generation_dir(generation) / "summary.json").read_text())
        print(f"Cycle {generation}")
        for task_id, search in summary["search"].items():
            print(f"  search {task_id}: best workflow after each iteration {search['best_path']}")
        for task_id, teachers in summary["teachers"].items():
            print(
                f"  teachers {task_id}: {teachers['eligible']} eligible runs, "
                f"{teachers['train']} for training, {teachers['validation']} for validation"
            )
        print(f"  SFT: {summary['sft']['plan']}")
        print(f"  selected checkpoint: step {summary['sft']['selected_step']}")
    print("Models:")
    for index, spec in enumerate(models):
        print(f"  L{index}: {spec.model}")

    evaluate_run(run)
    print()
    print((run.run_dir / "eval" / "report.md").read_text(encoding="utf-8"))
    print(f"Sampling of the scripted model: {json.dumps(run.budget.snapshot())}")
    print(f"All files of the run are in {run.run_dir}")


if __name__ == "__main__":
    main()
