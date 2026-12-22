"""Sample Open or Close episodes in iTHOR training houses, in the benchmark's own format; molmospaces/collect.sh starts it.

MolmoSpaces' scripted expert tries every start; the ones it solves, balanced over object categories and houses, become
<out>/<task>/benchmark.json. Its trajectories stay in <out>/<task>/scripted, and the same command continues an interrupted run.
"""
import argparse
import subprocess
import sys
from pathlib import Path

import molmo_spaces
from molmo_spaces.configs.camera_configs import FrankaDroidCameraSystem
from molmo_spaces.data_generation.config.object_manipulation_datagen_configs import FrankaCloseDataGenConfig, FrankaOpenDataGenConfig
from molmo_spaces.data_generation.pipeline import ParallelRolloutRunner
from molmo_spaces.env.data_views import MlSpacesArticulationObject
from molmo_spaces.tasks.opening_task_samplers import OpenTaskSampler

BENCHMARK_CAMERAS = FrankaDroidCameraSystem(img_resolution=(624, 352))


class ArticulatedObjectSampler(OpenTaskSampler):
    """Skips free-standing objects without joints; OpenTaskSampler gives up the whole house on one."""

    def _has_grasps(self, pickup_obj, asset_uid):
        return isinstance(pickup_obj, MlSpacesArticulationObject) and super()._has_grasps(pickup_obj, asset_uid)


class OpenConfig(FrankaOpenDataGenConfig):
    camera_config: FrankaDroidCameraSystem = BENCHMARK_CAMERAS


class CloseConfig(FrankaCloseDataGenConfig):
    camera_config: FrankaDroidCameraSystem = BENCHMARK_CAMERAS


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("task", choices=["open", "close"])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--samples-per-house", type=int, default=50)
    p.add_argument("--episodes", type=int, default=1000)
    p.add_argument("--workers", type=int, default=24)
    p.add_argument("--houses", type=int, nargs="+", help="default: every training house")
    args = p.parse_args()
    out = args.out.resolve() / args.task

    config = {"open": OpenConfig, "close": CloseConfig}[args.task](num_workers=args.workers, output_dir=out / "scripted")
    sampler = config.task_sampler_config
    sampler.samples_per_house, sampler.house_inds, sampler.task_sampler_class = args.samples_per_house, args.houses, ArticulatedObjectSampler
    sampler.max_allowed_sequential_irrecoverable_failures = sys.maxsize   # a worker does not quit over houses without a start
    config.save_config()
    ParallelRolloutRunner(config).run()

    scripts = Path(molmo_spaces.__file__).parents[1] / "scripts/benchmarks"
    for script, *arguments in (
            ("create_json_benchmark.py", "--base_path", config.output_dir, "--output_path", out, "--num_episodes", args.episodes),
            ("patch_benchmarks.py", "--benchmarks_dir", out, "--task_type", args.task),
            ("patch_task_descriptions.py", out / "benchmark.json", "--task-type", args.task, "--word-num", 1)):
        subprocess.run([sys.executable, scripts / script, *map(str, arguments)], check=True)


if __name__ == "__main__":
    import sample_episodes   # the workers and create_json_benchmark.py unpickle the classes above by this module name
    sample_episodes.main()
