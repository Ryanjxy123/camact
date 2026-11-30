"""Load the official release's scoring implementation."""

if __package__ == "evaluator":
    from scoring.adapter import invalid_task, load_rubric, read_rubric
    from scoring.evaluator import score_episode
else:
    from ..scoring.adapter import invalid_task, load_rubric, read_rubric
    from ..scoring.evaluator import score_episode


def official_task(task_dir):
    return len(task_dir.parents) >= 3 and (task_dir.parents[2] / "scoring" / "scoring_config.json").is_file()
