"""项目内的规范路径，避免各模块自行猜测目录层级。"""

from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parents[1]   # src/ccf
SRC_ROOT = PACKAGE_ROOT.parent                        # src
PROJECT_ROOT = SRC_ROOT.parent                        # 项目根（含 pyproject.toml）
WORKSPACE_ROOT = PROJECT_ROOT.parent                  # 论文工作区（含 paper_v2/、data/）
PAPER_V2_ROOT = WORKSPACE_ROOT / "paper_v2"           # 历史实验产物（results/docs/figures）

MODULE_PATHS = {
    "alibaba_trace_preprocess.py": "data/alibaba_trace_preprocess.py",
    "analyze_data_diversity.py": "data/analyze_data_diversity.py",
    "analyze_data_subset.py": "data/analyze_data_subset.py",
    "analyze_paper_assignments.py": "analysis/analyze_paper_assignments.py",
    "analyze_v3_suite.py": "analysis/analyze_v3_suite.py",
    "audit_fused_scheduler.py": "analysis/audit_fused_scheduler.py",
    "audit_replay_results.py": "analysis/audit_replay_results.py",
    "behavior_evaluation.py": "models/behavior_evaluation.py",
    "behavior_gnn_numpy.py": "models/behavior_gnn_numpy.py",
    "behavior_models.py": "models/behavior_models.py",
    "benchmark_single_dataset.py": "analysis/benchmark_single_dataset.py",
    "build_balanced_schedule_sample.py": "data/build_balanced_schedule_sample.py",
    "build_cabin_map.py": "data/build_cabin_map.py",
    "build_ccf_inputs.py": "data/build_ccf_inputs.py",
    "build_paper_v2_inputs.py": "data/build_paper_v2_inputs.py",
    "build_pressure_pilot.py": "data/build_pressure_pilot.py",
    "ccf_modules.py": "scheduling/ccf_modules.py",
    "ccf_replay_v2.py": "scheduling/ccf_replay_v2.py",
    "ccf_replay_v3.py": "scheduling/ccf_replay_v3.py",
    "check_citations.py": "tables/check_citations.py",
    "check_latex_inputs.py": "tables/check_latex_inputs.py",
    "clean_alibaba_v2020.py": "data/clean_alibaba_v2020.py",
    "continuous_fused_input.py": "data/continuous_fused_input.py",
    "cross_block_consistency.py": "analysis/cross_block_consistency.py",
    "enrich_alibaba_v2020.py": "data/enrich_alibaba_v2020.py",
    "evaluate_behavior_models.py": "models/evaluate_behavior_models.py",
    "evaluate_behavior_time_split.py": "models/evaluate_behavior_time_split.py",
    "experiment_protocol.py": "core/experiment_protocol.py",
    "fused_scheduler.py": "scheduling/fused_scheduler.py",
    "ga_baseline.py": "baselines/ga_baseline.py",
    "handover.py": "handover/handover.py",
    "heft_baseline.py": "baselines/heft_baseline.py",
    "inspect_paper_results.py": "analysis/inspect_paper_results.py",
    "make_paper_tables.py": "tables/make_paper_tables.py",
    "make_pressure_tables.py": "tables/make_pressure_tables.py",
    "make_refinement_tables.py": "tables/make_refinement_tables.py",
    "make_single_dataset_tables.py": "tables/make_single_dataset_tables.py",
    "merge_proposed_refs.py": "tables/merge_proposed_refs.py",
    "mip_highs_baseline.py": "baselines/mip_highs_baseline.py",
    "prose_facts.py": "tables/prose_facts.py",
    "reevaluate_comm.py": "analysis/reevaluate_comm.py",
    "rerun_window07.py": "experiments/rerun_window07.py",
    "research_validation.py": "experiments/research_validation.py",
    "run_ablation_study.py": "experiments/run_ablation_study.py",
    "run_all_baselines.py": "experiments/run_all_baselines.py",
    "run_ccf_benchmark.py": "experiments/run_ccf_benchmark.py",
    "run_ccf_scheduler.py": "experiments/run_ccf_scheduler.py",
    "run_continuous_full.py": "experiments/run_continuous_full.py",
    "run_continuous_pilot.py": "experiments/run_continuous_pilot.py",
    "run_experiment_simple_logging.py": "experiments/run_experiment_simple_logging.py",
    "run_experiment_with_logging.py": "experiments/run_experiment_with_logging.py",
    "run_fused_overnight.py": "experiments/run_fused_overnight.py",
    "run_fused_pilot.py": "experiments/run_fused_pilot.py",
    "run_fused_suite.py": "experiments/run_fused_suite.py",
    "run_main_experiment.py": "experiments/run_main_experiment.py",
    "run_multi_window.py": "experiments/run_multi_window.py",
    "run_overnight_experiments.py": "experiments/run_overnight_experiments.py",
    "run_paper_baselines.py": "experiments/run_paper_baselines.py",
    "run_paper_matrix.py": "experiments/run_paper_matrix.py",
    "run_paper_v2_fast.py": "experiments/run_paper_v2_fast.py",
    "run_paper_v3.py": "experiments/run_paper_v3.py",
    "run_scalability.py": "experiments/run_scalability.py",
    "run_sensitivity.py": "experiments/run_sensitivity.py",
    "run_single_dataset_paper.py": "experiments/run_single_dataset_paper.py",
    "run_single_method_parallel.py": "experiments/run_single_method_parallel.py",
    "run_sota_baselines.py": "experiments/run_sota_baselines.py",
    "run_synthetic_scale_ext.py": "experiments/run_synthetic_scale_ext.py",
    "run_truncated_experiment.py": "experiments/run_truncated_experiment.py",
    "smart_diversity_sample.py": "data/smart_diversity_sample.py",
    "smoke_test.py": "baselines/smoke_test.py",
    "sota_baselines.py": "baselines/sota_baselines.py",
    "task_resource_graph.py": "scheduling/task_resource_graph.py",
    "truncate_to_100k.py": "data/truncate_to_100k.py",
    "window_diagnostics.py": "analysis/window_diagnostics.py",
    "zero_comm_control.py": "experiments/zero_comm_control.py",
    "zero_comm_equivalence.py": "experiments/zero_comm_equivalence.py",
}


def module_path(relative):
    """包内相对路径 -> 绝对路径，例如 module_path("scheduling/ccf_replay_v2.py")。"""
    return PACKAGE_ROOT / relative


def module_path_for(name):
    """扁平文件名 -> 包内绝对路径，例如 module_path_for("ccf_replay_v2.py")。"""
    try:
        return PACKAGE_ROOT / MODULE_PATHS[name]
    except KeyError:
        raise KeyError(f"{name} 不在 ccf 包内；shell 启动器请用 script_path()") from None


def script_path(name):
    """scripts/ 下的 shell 启动器绝对路径。"""
    return PROJECT_ROOT / "scripts" / name
