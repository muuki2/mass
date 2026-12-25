"""Multi-Agent Self-Supervision (MASS) with CAMEL agents on Tinker.

MASS is a method for recursive self-improvement (arXiv:2610.12176). One model
is the task solver, the evaluator and the workflow optimizer. The method
alternates two steps:

* :func:`optimize_workflows` (Algorithm 2) finds a multi-agent workflow for
  each training task.
* :func:`collect_teachers` and :func:`train_sft` (Algorithm 3) run the tasks
  with their workflows, select the best trajectories, and fine-tune the model
  on the conversations of the orchestrator and of the sub-agents.

:class:`MassRun` is the full loop (Algorithm 1).

The package uses camel-tinker for the model calls, the records, the datasets
and the rendering. Thus the training data is the tokens that the model sampled.
"""

from .collect import CollectConfig, TeacherSet, collect_teachers
from .config import EvaluatorConfig, ExternalConfig, MassConfig, load_config
from .dataset import (
    RenderStats,
    Window,
    episode_conversations,
    pack_examples,
    render_windows,
    split_windows,
)
from .evaluate import WinTable, bare_rollouts, evaluate_run, head_to_head
from .evaluator import Comparison, Judgment, PairwiseEvaluator, agreement, win_share
from .executor import AgentConfig, Episode, MultiAgentExecutor
from .loop import MassRun
from .models import (
    BackendFactory,
    CamelModel,
    ModelSpec,
    SamplingBudget,
    SamplingBudgetExceeded,
    TinkerModel,
    resolve_renderer,
)
from .optimizer import Proposal, WorkflowOptimizer
from .prompts import GENERIC_DIRECTIVE, TEACHER_DIRECTIVE, compose_prompt
from .search import Iteration, SearchConfig, SearchResult, optimize_workflow, optimize_workflows
from .sft import SFTConfig, SFTPlan, SFTResult, draw_schedule, learning_rate_at, train_sft
from .tasks import Task, load_tasks, split_tasks
from .tournament import bradley_terry, ranking, round_robin, sparse_design
from .workflow import (
    Subagent,
    Workflow,
    WorkflowError,
    WorkflowLimits,
    edit_size,
    parse_workflow,
    seed_workflow,
)
from .workspace import Workspace, protect_process, workspace_digest

__version__ = "0.2.0"

__all__ = [
    "GENERIC_DIRECTIVE",
    "TEACHER_DIRECTIVE",
    "AgentConfig",
    "BackendFactory",
    "CamelModel",
    "CollectConfig",
    "Comparison",
    "Episode",
    "EvaluatorConfig",
    "ExternalConfig",
    "Iteration",
    "Judgment",
    "MassConfig",
    "MassRun",
    "ModelSpec",
    "MultiAgentExecutor",
    "PairwiseEvaluator",
    "Proposal",
    "RenderStats",
    "SFTConfig",
    "SFTPlan",
    "SFTResult",
    "SamplingBudget",
    "SamplingBudgetExceeded",
    "SearchConfig",
    "SearchResult",
    "Subagent",
    "Task",
    "TeacherSet",
    "TinkerModel",
    "WinTable",
    "Window",
    "Workflow",
    "WorkflowError",
    "WorkflowLimits",
    "WorkflowOptimizer",
    "Workspace",
    "__version__",
    "agreement",
    "bare_rollouts",
    "bradley_terry",
    "collect_teachers",
    "compose_prompt",
    "draw_schedule",
    "edit_size",
    "episode_conversations",
    "evaluate_run",
    "head_to_head",
    "learning_rate_at",
    "load_config",
    "load_tasks",
    "optimize_workflow",
    "optimize_workflows",
    "pack_examples",
    "parse_workflow",
    "protect_process",
    "ranking",
    "render_windows",
    "resolve_renderer",
    "round_robin",
    "seed_workflow",
    "sparse_design",
    "split_tasks",
    "split_windows",
    "train_sft",
    "win_share",
    "workspace_digest",
]
