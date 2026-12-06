# DeskCheck 本地应用（Task 5）

对比同一机位的前后两张桌面照片，报告物体变化（新增 / 移除 / 移动 / 不变）。

## 1. 应用形态与技术栈

| 层 | 技术 | 位置 |
| --- | --- | --- |
| 前端 | Next.js 15.5.29 + React 19 + TypeScript + Tailwind CSS | `app/frontend/` |
| 后端 | FastAPI + uvicorn（Python 3.14） | `app/backend/server.py` |
| 推理 | ultralytics 8.4.224 + torch 2.11.0+cu128 | 复用 `tools/` |
| 状态判定 | **复用 `tools/eval_states.py` 的冻结规则**，未重写 | `predict_events` / `displacement` / `pick_best` |

前端通过 Next.js 的 `rewrites` 把 `/api/*` 代理到 `127.0.0.1:8000`，浏览器只看到同源请求
（无 CORS、无混合内容）。

## 2. 启动

在仓库根目录启动后端：

```bash
~/venvs/deskcheck/bin/python app/backend/server.py --port 8000
```

另开一个终端启动前端：

```bash
cd app/frontend && npm run dev
```

打开 <http://127.0.0.1:3001>。后端没起来时页面仍能打开，此时不能分析图片。

这台 Windows 上 3000 端口无法绑定（`netstat` 看不到占用进程，但 `listen` 返回 `EADDRINUSE`，常见于 Hyper-V 保留端口）。所以前端开发端口是 **3001**。

依赖装在项目里：`app/frontend/node_modules`。Windows PowerShell 和 WSL 都从这里找 `next`。第一次或依赖缺失时，在 `app/frontend` 执行 `npm install`。不要把 `node_modules` 链到仓库外的目录，Windows 认不出那种链接，会报 `next 不是内部或外部命令`。

`bash app/start.sh` 是可选的旧脚本。日常启动不用它。

## 3. 加载的 checkpoint 与阈值（须与评测一致）

| 项 | 值 | 出处 |
| --- | --- | --- |
| 权重 | `analysis/results/final_model/best.pt`（6.4 MB） | 与 `cmp_lwneck05_s0_retr0/best.pt` md5 相同 |
| 模型 | 我们自己微调的 YOLOv8n（分层 lr：backbone 0.1× / neck 0.5× / head 1.0×，固定 60 epoch） | `docs/progress/task2/2026-12-03-微调方式对比矩阵最终结果.md` |
| `app_conf` | **0.25** | `tools/eval_states.py` argparse default |
| `tau` | **0.03** | `tools/dataset_format.py:TAU`（冻结） |
| `imgsz` | 1280 | `tools/eval_states.py` / `eval_detector.py` |
| `conf` | 0.001 | 同上 |
| `iou`（NMS） | 0.7 | 同上 |

**启动时会自动校验**：后端启动时读取 `tools/eval_states.py` 与 `tools/eval_detector.py`
的 argparse 默认值，与自己的常量逐项比对，**不一致就拒绝启动**。
界面顶部的参数面板显示"参数校验：与评测一致"。

## 4. 界面

- **参数面板**：权重路径、app_conf、τ、imgsz、NMS IoU、参数校验结果
- **上传区**：before / after 各一张图
- **带框图**：SVG 叠加层，框坐标是原图像素，`viewBox` 用后端返回的 `image_size`，
  因此任何缩放下框都清晰；标签显示类别与置信度
- **变化列表**：按 新增 / 移除 / 移动 / 不变 分组，每行给出 d、与 τ 的倍数关系、前后置信度
- **交互**：点击列表行高亮该物体在两张图上的框；勾选"显示全部候选框"可看到
  conf < 0.25 的低置信候选（默认不显示，因为应用阈值是 0.25）

## 5. 实测验证

用 `G1_P10`（GT 含 移除 + 移动 + 不变 三态）端到端跑通：

| 类别 | GT | 应用输出 | d |
| --- | --- | --- | --- |
| bottle | 不变 | 不变 | 0.0007 |
| calculator | 移除 | 移除 | — |
| mouse | 移动 | 移动 | 0.0671 |

**3/3 与 GT 一致**，且与 Task 4 文档记录的成功案例 A 数值逐位相同
（见 `docs/progress/task4/2026-12-04-案例归因与误差画像.md` §1.1），
证明应用与评测走的是同一套规则。

延迟（RTX 4060）：推理 0.4 s，含上传的端到端 0.8 s。

## 6. 分步启动

```bash
# 后端（需要带 torch 的 venv）
~/venvs/deskcheck/bin/python app/backend/server.py --port 8000
# 自检：后端参数与评测是否一致
~/venvs/deskcheck/bin/python -c "import sys; sys.path.insert(0,'app/backend'); import server; print(server._check_params_match_eval())"
# 期望输出 []

# 前端
cd app/frontend && npm run dev
```

接口：

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| GET | `/api/health` | 存活与模型是否加载 |
| GET | `/api/config` | 模型路径、推理参数、类别表、参数校验结果 |
| POST | `/api/analyze` | multipart：`before` + `after` → 事件 + 检出框 + 耗时 |

## 7. 已知限制

- **只支持单模型**。AGENTS.md 的分工模型提到"共用 Application 同时跑三人的模型"，
  当前只实现了 retr0 一方的模型；另两方交付后由整合阶段扩展。
- **每类最多一个实例**（基础范围假设，与评测一致）。同类多实例时取置信度最高的那个。
- **依赖带 torch 的 venv**；系统 `python3` 没有 torch，无法启动后端。
- 8 GB 内存机器上训练曾因 `workers>0` 死机，本应用推理是单进程无 DataLoader，不涉及该问题。

## 8. 目录

```
app/
  backend/server.py          FastAPI 后端（推理 + 状态判定）
  frontend/
    app/page.tsx             主页面
    app/layout.tsx           布局
    components/BoxedImage.tsx  带框图（SVG 叠加）
    components/ChangeList.tsx  变化列表
    lib/types.ts             与后端对齐的类型 + 状态样式
    next.config.mjs          /api 代理到 127.0.0.1:8000
  start.sh                   可选的旧启动脚本，日常不用
```
