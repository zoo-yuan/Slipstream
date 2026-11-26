"""t3_sweep 微调臂接线（2026-11-26 夜战）。

臂字典里的 "@load_model_path" 是 pufferl 的**顶层**键（pufferl.train 读 args["load_model_path"]），
不能走 run_worker 的 "<section>.<key>" 路由；且 pufferl 的自动续训在 load_model_path 存在时
失效（pufferlib/pufferl.py:1959 `if not resume_state_path and not args.get("load_model_path")`），
所以崩溃重试时必须把本臂自己的 trainer_state.pt 显式交给 train.resume_state_path。
"""

from pathlib import Path
import importlib.util
import sys

_SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "t3_sweep.py"


def _load_module():
    saved = sys.argv
    sys.argv = ["t3_sweep.py"]  # load_config 把 argv 当 hydra override，import 期间清空
    try:
        spec = importlib.util.spec_from_file_location("t3_sweep_finetune_under_test", _SCRIPT)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod
    finally:
        sys.argv = saved


def test_finetune_init_sets_top_level_load_model_path_and_pops_key(tmp_path):
    mod = _load_module()
    cfg = {"load_model_path": None, "train": {}, "env": {}, "vec": {}}
    arm = {"@load_model_path": "art/x/models/m.pt", "goal_speed_mode": "lane_limit"}
    mod.apply_finetune_init(cfg, arm, tmp_path)
    assert cfg["load_model_path"] == "art/x/models/m.pt"
    assert "resume_state_path" not in cfg["train"]  # 首跑：优化器从零开始
    assert "@load_model_path" not in arm  # 弹出，通用路由循环不会把它塞进 cfg["env"]
    assert arm["goal_speed_mode"] == "lane_limit"  # 其余覆盖键原样保留


def test_finetune_retry_resumes_own_trainer_state(tmp_path):
    mod = _load_module()
    (tmp_path / "trainer_state.pt").write_bytes(b"stub")
    cfg = {"load_model_path": None, "train": {}, "env": {}}
    mod.apply_finetune_init(cfg, {"@load_model_path": "art/x.pt"}, tmp_path)
    assert cfg["load_model_path"] == "art/x.pt"
    assert cfg["train"]["resume_state_path"] == str(tmp_path / "trainer_state.pt")


def test_scratch_arm_is_untouched(tmp_path):
    mod = _load_module()
    cfg = {"load_model_path": None, "train": {}, "env": {}}
    arm = {"goal_speed_mode": "lane_limit"}
    mod.apply_finetune_init(cfg, arm, tmp_path)
    assert cfg["load_model_path"] is None
    assert cfg["train"] == {}
    assert arm == {"goal_speed_mode": "lane_limit"}


def test_finetune_arm_is_declared_with_e3_recipe(tmp_path):
    mod = _load_module()
    ft = dict(mod.ARMS["RM_n3l1_ft"])
    init = ft.pop("@load_model_path")
    assert init.endswith(".pt")
    assert ft == mod.ARMS["RM_n3l1"], "微调臂与从头臂的唯一差别必须是 @load_model_path"


def test_full_pool_finetune_arm_differs_only_by_init(tmp_path):
    mod = _load_module()
    ft = dict(mod.ARMS["RM_full_ft"])
    assert ft.pop("@load_model_path").endswith(".pt")
    assert ft == mod.ARMS["RM_full"]
    # 全池恢复 E3 配方的限速随机化（zone section 已补），且不再带 RM_n3l1 的显式关闭项语义混淆
    assert mod.ARMS["RM_full"]["env.speed_limit_random_prob"] == 1.0
    assert mod.ARMS["RM_full"]["env.num_maps"] == 12


def test_rehearsal_finetune_arm_pool_and_recipe(tmp_path):
    # 带排练的微调：CARLA 8 城 + nuPlan 4 城，限速随机化保持 E3 原配方（全部带 zone section），E3 初始化
    mod = _load_module()
    arm = dict(mod.ARMS["RM_mix_ft"])
    assert arm.pop("@load_model_path").endswith(".pt")
    assert arm["env.map_dir"] == "artifacts/realmaps/bins_mix12" and arm["env.num_maps"] == 12
    assert arm["env.speed_limit_random_prob"] == 1.0
    assert arm["goal_speed_mode"] == "lane_limit" and arm["train.ent_coef"] == 0.05
