# AGENTS.md — Slipstream

## 仓库定位

Slipstream = **TerraZero 复刻主仓**。基线 = 上游 PufferDrive `3.0`（`2c1ca3e4`，tag `baseline/pufferdrive-3.0-2c1ca3e4`），保留完整上游历史。

- `upstream` remote = `Emerge-Lab/PufferDrive`，**只读**：只 fetch/merge 跟进上游，**永不 push**。
- `origin` remote = `zoo-yuan/Slipstream`（本仓远端）。
- 兄弟仓 `../PufferDrive` = Nova bridge 线（`ACTION_TYPE_CONTROL` WIP）+ strata 文档语境；本仓对其**只读引用**，不在那边提交复刻代码。`origin/9_bernhard_dev` = 挖矿源（噪声块/权重按需 cherry-pick，见 wayfinder 地图「基底裁决」票）。

## 放置规则

- `.wayfinder/` — TerraZero 复刻 effort 的 wayfinder 地图与票（约定见 `.wayfinder/TRACKER.md`；调研产物在 `.wayfinder/research/`）。
- `docs/` — strata 层：`docs/STATE.md` 为 grounding 真值（as-of 指针须与最新 commit 同步）；日期前缀文档 = 冻结叙事，新写入须在 STATE.md 台账登记。
- 仿真内核改动（`pufferlib/ocean/drive/`）遵循上游 PufferDrive 信任边界：外部配置 init 前校验；热路径（c_step/obs/collision）零 malloc。

## 环境

- **Python 运行时零依赖兄弟仓（2026-11-09 本地化）**：本仓自持 `.venv/`（torch 2.14.1+cu126、gymnasium 齐备）与地图 bin `pufferlib/resources/drive/binaries/carla/`；一切命令用 `.venv/bin/python`。`../PufferDrive` 仅存两种合法引用：git 上游/挖矿源（只读）与 strata 文档语境。内核构建：`NO_TRAIN=1 .venv/bin/python setup.py build_ext --inplace --force`。
- 本机网络走代理 `127.0.0.1:7980`；git 已配 repo-local `http.version=HTTP/1.1`（HTTP/2 过代理握手失败）。大包传输（fetch/push 全历史）可能超时。
- 工作语言：中文。
- **汇报纪律（owner 2026-11-30）**：每次汇报必须附带可视化检查产物（交互式页面/回放画廊，如 `artifacts/val14-scn-gallery/index.html`、`artifacts/g1/galleries/`），生成器入 `scripts/`、报告页入 `artifacts/` 白名单；纯文字汇报不合格。实验完毕重生成导航页：`.venv/bin/python scripts/t7_artifacts_index.py`（入口 `artifacts/index.html`，内置死链自检）。
