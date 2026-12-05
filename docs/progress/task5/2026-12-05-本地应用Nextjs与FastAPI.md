# Task 5 本地应用：Next.js + FastAPI（2026-12-05）

成员：retr0 ｜ 覆盖：应用形态与技术栈 / 启动与使用说明 / checkpoint 与阈值 / 带框图与变化列表

> 应用代码在 `app/`，完整说明见 [app/README.md](../../../app/README.md)。

---

## 0. 结论速览

| 要求 | 状态 | 落点 |
| --- | --- | --- |
| 应用形态与技术栈 | ✅ | Next.js 15.5.29 + React 19 + TypeScript + Tailwind；后端 FastAPI + uvicorn |
| 启动与使用说明 | ✅ | `bash app/start.sh`，说明见 `app/README.md` |
| 加载的 checkpoint 与阈值（须与评测一致） | ✅ | `final_model/best.pt`；**启动时自动校验**，不一致则拒绝启动 |
| 带框图与变化列表的展示效果 | ✅ | SVG 叠加框 + 分组变化列表，已用真实数据对截图验证 |

---

## 1. 形态与技术栈

| 层 | 技术 | 说明 |
| --- | --- | --- |
| 前端 | Next.js 15.5.29 + React 19 + TypeScript + Tailwind CSS | `app/frontend/` |
| 后端 | FastAPI 0.165 + uvicorn 0.55（Python 3.14） | `app/backend/server.py` |
| 推理 | ultralytics 8.4.224 + torch 2.11.0+cu128 | 复用 `tools/` |
| 状态判定 | **复用 `tools/eval_states.py` 的冻结规则，未重写** | `predict_events` / `displacement` / `pick_best` |

前端用 Next.js 的 `rewrites` 把 `/api/*` 代理到 `127.0.0.1:8000`，浏览器只发同源请求。

**为什么不用系统 python**：系统 `python3`（3.14.3）没有 torch，后端必须用
`~/venvs/deskcheck/bin/python` 启动。

---

## 2. 阈值与评测一致（Task 5 的硬要求）

| 项 | 值 | 出处 |
| --- | --- | --- |
| 权重 | `analysis/results/final_model/best.pt`（6.4 MB） | 与 `cmp_lwneck05_s0_retr0/best.pt` md5 相同（`fbd9c960…`） |
| 模型 | 我们自己微调的 YOLOv8n（backbone 0.1× / neck 0.5× / head 1.0×，固定 60 epoch） | Task 2 最终方案 |
| `app_conf` | **0.25** | `tools/eval_states.py` argparse default |
| `tau` | **0.03** | `tools/dataset_format.py:TAU`（冻结） |
| `imgsz` / `conf` / `iou` | 1280 / 0.001 / 0.7 | `tools/eval_states.py` + `tools/eval_detector.py` |

**防漂移机制**：后端启动时读两个评测脚本的 argparse 默认值，与自己的常量逐项比对，
**不一致就拒绝启动**。实测：

```
$ ~/venvs/deskcheck/bin/python -c "import sys; sys.path.insert(0,'app/backend'); import server; print(server._check_params_match_eval())"
[]
```

界面顶部参数面板显示"参数校验：与评测一致"。

实现时踩的一个坑：`--tau` 的 default 写的是 `TAU`（变量）不是字面量，第一版正则匹配不到，
误判为"无法读取默认值"导致拒绝启动。改为先试 `float(expr)`、失败再从 `dataset_format` 解析名字。

---

## 3. 界面与展示效果

- **参数面板**：权重、app_conf、τ、imgsz、NMS IoU、参数校验结果
- **带框图**：SVG 叠加层，框坐标是原图像素，`viewBox` 取后端返回的 `image_size`，
  任何缩放下框都清晰；标签显示类别 + 置信度
- **变化列表**：按 新增 / 移除 / 移动 / 不变 分组，每行给 d、与 τ 的倍数、前后置信度
- **交互**：点击行高亮该物体的框；勾选"显示全部候选框"可看 conf < 0.25 的候选

### 3.1 实测验证（`G1_P10`，GT 含 移除+移动+不变）

| 类别 | GT | 应用输出 | d |
| --- | --- | --- | --- |
| bottle | 不变 | 不变 | 0.0007 |
| calculator | 移除 | 移除 | — |
| mouse | 移动 | 移动 | 0.0671 |

**3/3 与 GT 一致**，且与
[Task 4 案例归因文档](../task4/2026-12-04-案例归因与误差画像.md) §1.1 记录的成功案例 A
数值**逐位相同** → 应用与评测走同一套规则。

延迟（RTX 4060）：推理 0.4 s，含上传端到端 0.8 s。

---

## 4. 过程中修掉的两个 bug

### 4.1 FastAPI 的 `UploadFile` 作用域

`from __future__ import annotations` 把所有注解变成字符串，FastAPI 用模块全局命名空间解析。
`UploadFile` 写在 `build_app()` 内部 → 路由在**请求时**才炸：

```
pydantic.errors.PydanticUserError: TypeAdapter[...UploadFile...] is not fully defined
```

修法：导入后发布到模块全局（`globals()["UploadFile"] = UploadFile`）。

### 4.2 框位置错位（截图才发现）

预览页的图被缩到 1600×1200，而 API 返回的是**原图 4032×3024** 的框坐标，
`viewBox` 用错尺寸 → 框画在完全错误的位置。

修法：组件以**后端返回的 `image_size`** 为准（不是浏览器实际显示的尺寸），
并把 `preserveAspectRatio` 从 `none` 改为 `xMidYMid meet`，防止预览图比例与原图不同时拉伸。

> 真实上传流程本来就是原图，不受影响；但组件现在对"图被重新编码/缩放"也稳。

### 4.3 高亮与"显示全部"优先级

原先 `highlightClass` 存在时直接过滤掉其他框，导致勾选"显示全部候选框"无效。
改为：高亮类总是画，其余按 `showAll || conf >= 0.25`。

---

## 5. 性能：NTFS 挂载盘是瓶颈

`/mnt/e` 是 Windows 挂载盘（读速约 7.6 MB/s），Next.js 要读几万个 small file：

| 位置 | `npm install` | 首页首次加载 |
| --- | --- | --- |
| `/mnt/e`（NTFS） | **> 600 s 超时** | 170 s |
| `~/deskcheck_app`（ext4） | **25 s** | **4.2 s** |

`app/start.sh` 因此把前端源码同步到 ext4 工作副本再启动（源码真源仍在仓库）。
与 AGENTS.md 记的"数据搬 ext4，读速 43→886 MB/s"是同一个解法。

另外 `npm install` 提示 `next@15.1.6` 有安全漏洞（CVE-2025-66478），已升到 **15.5.29**
（15.x 最新，无警告）。

---

## 6. 范围决定：不做三人模型对比

AGENTS.md 的分工模型提到"共用 Application 同时跑三人的模型做横向对比"。
**本次不做**，理由：

1. 另两位成员的模型尚未交付（`analysis/results/` 45 个目录全是 `_retr0`）；
2. 三方对比属整合阶段，不是 Task 5「Local Application」的要求。

应用当前**固定加载单一模型**（`final_model/best.pt`）。另两方交付后，
由整合阶段扩展为模型切换/并列对比。

---

## 7. 已知限制

| 限制 | 说明 |
| --- | --- |
| 单模型 | 见 §6 |
| 每类最多一个实例 | 基础范围假设，与评测一致；同类多实例取最高置信 |
| 必须用带 torch 的 venv | 系统 `python3` 无 torch |
| 未做鉴权 | 仅监听 `127.0.0.1`，本地使用 |

---

## 8. 溯源

| 项 | 出处 |
| --- | --- |
| 应用代码 | `app/backend/server.py`、`app/frontend/` |
| 启动说明 | `app/README.md`、`app/start.sh` |
| 阈值出处 | `tools/eval_states.py`、`tools/eval_detector.py`、`tools/dataset_format.py` |
| 模型 | `analysis/results/final_model/`（含其 README 与 manifest.json） |
| 成功案例 A 数值 | `docs/progress/task4/2026-12-04-案例归因与误差画像.md` §1.1 |
| NTFS 读速 | AGENTS.md 环境说明；本次实测 install/加载耗时 |
