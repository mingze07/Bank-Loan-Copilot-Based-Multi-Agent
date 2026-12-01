# Bank Loan Copilot · 银行信贷智能助手

基于 Multi-Agent 架构的银行贷款咨询与产品推荐系统。用户在对话窗口里用自然语言提问，系统完成贷款知识问答、客户画像补全、风险预评估、产品匹配，以及额度 / 利率 / 月供测算，并以流式方式返回可解释的结果。

核心设计原则：**LLM 负责语义理解与自然语言表达，规则模型负责金融判断。** 产品准入、额度计算、利率定价、月供约束和风控决策都由确定性规则完成，不交给大模型自由生成，以保证结果稳定、可解释、可审计。

> 本项目为学习与演示用途，客户数据、产品配置和征信 / 合规工具均为 Mock 实现，不构成任何真实的信贷建议。

## 功能

- **多轮对话式贷款办理**：上下文管理、客户身份识别（手机号 / 客户号）、画像缺失字段追问
- **意图识别与路由**：知识咨询、产品推荐、通用闲聊分流到不同 Agent
- **客户画像**：查询正式客户画像，并与对话中补充的临时信息合并
- **风险预评估**：规则引擎 + 征信 / 合规工具调用，支持通过、拒绝、补件、人工复核等分支
- **产品推荐**：准入规则、额度模型、利率模型、还款模型、月供上限约束、排序与“无匹配原因”说明
- **贷款知识问答（RAG）**：基于 FAISS 的向量检索
- **流式输出**：SSE 逐步返回生成内容
- **安全与审计**：API Key 鉴权（支持多 Key 与读写权限）、请求审计日志、统一错误响应

## 技术栈

| 层 | 技术 |
| --- | --- |
| Web / 接口 | FastAPI、Uvicorn、Pydantic v2 |
| Agent 编排 | LangGraph、LangChain、自研 Agent Runtime 与 Skill 层 |
| LLM | OpenAI SDK（兼容 OpenAI 协议的模型服务均可） |
| 状态与异步 | Redis、Celery |
| 检索 | FAISS |
| 前端 | Vue 3（单页 `index.html`，CDN 引入） |
| 部署与测试 | Docker Compose、pytest、Prometheus client |

## 架构

```text
浏览器 /app
  └─ POST /api/v1/supervisor/chat/stream
       └─ DialogueService
            ├─ IntentRecognitionAgent      意图识别 + 槽位提取
            ├─ Planner                     任务规划
            ├─ LoanKnowledgeAgent          贷款知识问答（RAG）
            ├─ CustomerProfileAgent        客户画像补全
            ├─ RiskAssessmentAgent         风险评估
            ├─ ProductRecommendationAgent  产品匹配与测算
            └─ SSE 流式返回
```

审批链路在 LangGraph 中显式编排为状态图：

```text
planner → knowledge → loan → risk → cross_check → decision → summary
```

Agent 通过 `mcp_gateway` 统一调用外部工具（客户、征信、合规、计算器、规则引擎等），默认使用 Mock Provider，可通过配置切换为真实服务。

## 目录结构

```text
.
├── bank_loan_copilot_python/
│   ├── main.py            # 服务入口
│   ├── supervisor_app/    # 对话编排、意图识别、Agent 路由、规划、流式输出
│   ├── knowledge_app/     # 贷款知识问答与 RAG
│   ├── loan_app/          # 客户画像、产品配置、额度 / 利率 / 还款模型、产品推荐
│   ├── risk_app/          # 风险评估、规则引擎、审批意见生成
│   ├── mcp_gateway/       # 工具与外部能力接入层
│   └── common/            # LLM 封装、Agent Runtime、Skill、向量检索、审计、安全
├── frontend/index.html    # 前端对话页面
├── tests/                 # 单元与端到端测试
├── Dockerfile
├── docker-compose.yml
└── requirements.txt
```

## 快速开始

### 环境要求

- Python 3.13（推荐）
- Redis（必须）
- 可选：OpenAI 或兼容模型的 API Key；Docker / Docker Compose

### 本地运行

```bash
# 1. 配置
cp .env.example .env
# 编辑 .env，至少设置：
#   REDIS_URL=redis://127.0.0.1:6379/0
#   LLM_API_KEY=你的 key

# 2. 启动 Redis
docker run --name blc-redis -p 6379:6379 -d redis:7-alpine

# 3. 安装依赖（.env 自动加载依赖 python-dotenv）
pip install -r requirements.txt python-dotenv

# 4. 启动服务
uvicorn bank_loan_copilot_python.main:app --host 127.0.0.1 --port 8000 --reload
```

检查服务状态：

```bash
curl http://127.0.0.1:8000/health
```

浏览器打开 <http://127.0.0.1:8000/app> 即可开始对话。可以用内置的演示客户手机号（如 `17777777777`）体验完整的推荐流程。

没有 LLM Key 时服务仍可启动，但意图识别和通用问答能力会受影响。

### Docker Compose

Compose 默认开启鉴权，`.env` 中需要提供 `API_KEY`：

```bash
cp .env.example .env   # 设置 API_KEY 和 LLM_API_KEY
docker compose up --build
```

启动后访问 <http://127.0.0.1:8000/app>，在页面左侧的 API Key 输入框填入 `.env` 里的 `API_KEY`。

## 配置项

| 变量 | 说明 | 默认值 |
| --- | --- | --- |
| `APP_ENV` | 运行环境 | `development` |
| `API_PREFIX` | 接口前缀 | `/api/v1` |
| `REDIS_URL` | Redis 连接地址（必填） | 无 |
| `AUTH_ENABLED` | 是否开启 API Key 鉴权 | `false` |
| `API_KEY` / `API_KEYS` | 单 Key，或 `服务名:key:权限` 形式的多 Key | 无 |
| `AUDIT_LOG_PATH` | 审计日志路径 | `audit.log` |
| `TOOL_PROVIDER` | 工具提供方，`mock` 或真实服务 | `mock` |
| `TOOL_PROVIDER_BASE_URL` | 真实工具服务地址 | 无 |
| `AGENT_ENGINE` | 编排引擎 | `langgraph` |
| `LLM_API_PROVIDER` | 模型提供方 | `openai` |
| `LLM_API_KEY` | 模型 API Key | 无 |
| `LLM_API_MODEL` | 模型名称 | `gpt-4o-mini` |
| `OPENAI_API_BASE` | 模型服务地址，可指向兼容服务 | `https://api.openai.com/v1` |

## 接口

所有接口同时挂载在根路径和 `/api/v1` 前缀下，启动后可在 `/docs` 查看完整的 OpenAPI 文档。

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| POST | `/supervisor/chat/stream` | 对话（SSE 流式），前端主入口 |
| POST | `/supervisor/chat` | 对话（非流式） |
| GET | `/supervisor/session/{session_id}` | 查询会话状态 |
| POST | `/supervisor/submit` | 提交异步审批任务 |
| GET | `/supervisor/status/{task_id}` | 查询任务状态 |
| GET | `/supervisor/result/{task_id}` | 查询任务结果 |
| POST | `/knowledge/query` | 贷款知识问答 |
| POST | `/loan/recommend` | 产品推荐 |
| POST | `/risk/evaluate` | 风险评估 |
| POST | `/mcp/invoke` | 工具调用 |
| POST | `/mcp/agent` | Agent 调用 |
| GET | `/health` | 健康检查 |

调用示例：

```bash
curl -N -X POST http://127.0.0.1:8000/api/v1/supervisor/chat/stream \
  -H "Content-Type: application/json" \
  -d '{"user_id": "u1", "message": "我想申请贷款，手机号17777777777"}'
```

## 测试

测试依赖 Redis，运行前请先启动 Redis 并设置 `REDIS_URL`：

```bash
REDIS_URL=redis://127.0.0.1:6379/0 pytest
```

## 说明

- Celery Worker 为后续异步审批架构预留，只跑前端对话流程时不需要单独启动。
- 产品准入、额度、利率、还款与月供上限等模型的实现位于 `bank_loan_copilot_python/loan_app/services/`，风控规则位于 `bank_loan_copilot_python/risk_app/engine/`。

## 常见问题

| 现象 | 处理 |
| --- | --- |
| `REDIS_URL is required` | 检查 `.env` 是否配置了 `REDIS_URL` |
| Redis 连接失败 | 确认 Redis 已启动 |
| 前端返回 401 | `AUTH_ENABLED=true` 时需在页面填写 API Key |
| 回答效果差 | 检查 `LLM_API_KEY` 与模型配置 |
| Compose 报 `API_KEY is required` | 在 `.env` 中补上 `API_KEY` |

## 维护者

mingze（[@mingze07](https://github.com/mingze07)）
