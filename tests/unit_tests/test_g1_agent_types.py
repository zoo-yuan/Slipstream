"""G1 场景 bin 的 agent 类型必须用内核常量（pufferlib/ocean/drive/constants.h:26-30：
UNKNOWN 0 / VEHICLE 1 / PEDESTRIAN 2 / CYCLIST 3），bin 的 type 字段原样落盘、加载器不归一化。

2026-11-27 00:40 独立验证者发现：Apollo 场景里背景车与 ego 全被写成 UNKNOWN(0)——转换器把
`VEHICLE_TYPE` 写成 0 并把 Apollo 车辆类型 (5/0/1) 映射到 0。内核对 UNKNOWN 有专门分支
（drive.h set_start_position：`if (agent->type == UNKNOWN) continue;`），策略 obs 的类型特征
也因此是训练分布里没有的取值。仓内既有的正确参照：pufferlib/ocean/cosim/nuplan_bridge.py
`_NUPLAN_AGENT_TYPE = {"VEHICLE": 1, "PEDESTRIAN": 2, "BICYCLE": 3}`。
"""

import importlib.util
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))


def _builder():
    spec = importlib.util.spec_from_file_location("g1_bag_to_scenario_under_test", REPO / "scripts" / "g1_bag_to_scenario.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_apollo_vehicle_types_map_to_kernel_vehicle():
    from pufferlib.ocean.cosim.nuplan_bridge import _NUPLAN_AGENT_TYPE

    b = _builder()
    vehicle = _NUPLAN_AGENT_TYPE["VEHICLE"]
    assert b.VEHICLE_TYPE == vehicle == 1, "ego / 默认 agent 类型必须是内核的 VEHICLE(1)"
    assert b.APOLLO_TYPE_TO_AGENT == {
        5: vehicle, 0: vehicle, 1: vehicle,                       # Apollo 车辆类（含 UNKNOWN_UNMOVABLE 之外的 0/1）
        3: _NUPLAN_AGENT_TYPE["PEDESTRIAN"],                       # 2
        4: _NUPLAN_AGENT_TYPE["BICYCLE"],                          # 3
    }
    # 静态类不进 agents（仍是 objects）
    assert b.APOLLO_TYPE_STATIC == {2, 6}
