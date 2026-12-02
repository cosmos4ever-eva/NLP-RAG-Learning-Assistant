# RAG_teaching_assistant
基于 RAG 与知识图谱的 NLP 课程学习智能助手

## Layered Knowledge Library

系统使用两层知识库：项目维护者提供的 `course_materials/` 是只读的固定课程库，
学习者上传的 PDF/PPTX 则进入当前访问会话独享的个人索引。问答支持“课程资料＋
我的资料”“仅课程资料”“仅我的资料”三种检索范围，证据卡会明确标注来源类型。

个人资料按 `X-Demo-Visitor-ID` 的哈希命名空间隔离，不会进入公共课程索引；删除
文件后只重建该访问者的个人索引。当前公开 Demo 使用内存型会话存储，服务重启后
个人文件会清除。生产化时应将访问者标识替换为认证后的 `user_id`，并接入对象
存储和持久化数据库。项目维护者已确认固定课程课件可以公开，因此7份课件及人工
页摘要随部署版本发布，供所有访问者共享检索；用户个人上传仍与公共课程库隔离。

## Learning Agent

系统基于 LangChain 与 LangGraph 提供受控的 Planner–Executor 学习 Agent。
六类学习能力使用 LangChain 结构化工具封装；用户提交学习目标后，Planner
基于工具 Schema 选择下一步行动，LangGraph Executor 调用白名单工具，将
Observation 写入线程级短期会话状态，并循环至完成或触发停止条件。

```text
START -> Plan -> Tool Calling -> Observation -> Re-plan / Finish
                    |                         |
                    +-- Checkpoint / Trace ---+
```

当前工具：

- `course_qa`：基于课程证据和知识图谱回答问题；
- `concept_compare`：辨析易混概念；
- `learning_path`：生成前序学习路径；
- `generate_quiz`：生成结构化练习；
- `learning_report`：生成学习诊断；
- `create_todo`：写入下一步学习任务。

统一入口：

```http
POST /api/agent/run
Content-Type: application/json

{
  "goal": "先解释 Word2Vec 和 CBOW 的关系，再生成两道练习题",
  "max_steps": 4,
  "max_reflections": 1
}
```

Agent返回最终答复、下一步行动、工具调用记录和Planner–Executor Trace。
LangGraph的`InMemorySaver`以`session_id`作为`thread_id`保存线程级Checkpoint，
同一进程中的后续请求可复用最近20条工具Observation；服务重启后该短期状态会
清空。工具白名单、结构化决策、重复调用阻断、最大步数和失败降级共同约束执行。

Planner支持DeepSeek和ECNU模型供应商。有`DEEPSEEK_API_KEY`时默认使用
DeepSeek；否则使用`ECNUGPT_API_KEY`。也可以通过
`AGENT_MODEL_PROVIDER=deepseek|ecnu`固定供应商，通过`DEEPSEEK_MODEL`或
`ECNUGPT_MODEL`固定模型版本。

## Model Context Protocol (MCP)

项目提供独立的公共课程MCP Server，使支持MCP的Agent可以复用课程能力，而
不需要依赖Streamlit页面。MCP层只做协议适配，底层仍调用与网页相同的
Graph-RAG、知识图谱、学习路径和出题模块。

匿名MCP接口仅开放四项公共课程工具：

- `answer_course_question`：可溯源课程问答；
- `compare_course_concepts`：课程概念辨析；
- `generate_learning_path`：前序学习路径；
- `generate_practice`：生成课程练习。

练习工具默认 `include_answers=false`，返回题干、选项与来源，不返回参考答案或
解析；需要教师版材料时可显式传入 `include_answers=true`。每次限1至5题。
服务器固定说明和工具描述均要求客户端默认隐藏答案，用户无需额外说“不要展示
答案”。仅在用户明确索要参考答案或教师版材料时启用答案输出；提交作答后可提供
反馈。该说明约束客户端展示行为，无法阻止外部模型凭自身知识推断答案。

本机启动服务后，可注册到Codex客户端：

```powershell
codex mcp add nlp-course --url http://127.0.0.1:8001/mcp
```

在新聊天中请求“使用nlp-course解释Word2Vec和CBOW的关系，再生成两道练习题，
先不展示答案”，并在客户端提示时批准工具调用。服务进程需保持运行；HTTP注册
不会自动启动后端。非交互会话若禁止审批，工具可能被拒绝，这不代表模型调用成功。

学习诊断、个人资料和Todo写入涉及用户数据，尚未通过匿名MCP暴露。MCP还提供：

- `course://catalog`：7份固定公共课件目录；
- `course://concept/{concept_name}`：概念、图关系和课件证据；
- `course://evidence/{chunk_id}`：带文件名和页码的原始证据片段；
- `guided_learning`、`diagnose_and_plan`：用户主动选择的学习模板。

安装依赖后，从`backend/`目录启动远程Streamable HTTP服务：

```powershell
cd backend
python -m mcp_server
```

默认地址为`http://127.0.0.1:8001/mcp`。部署时也可以使用ASGI入口：

```powershell
uvicorn mcp_server.app:app --host 0.0.0.0 --port 8001
```

远程部署必须配置实际域名白名单，例如：

```text
MCP_ALLOWED_HOSTS=your-backend.example.com
MCP_ALLOWED_ORIGINS=https://your-client.example.com
```

多个值使用英文逗号分隔。未配置时只接受localhost请求，避免远程部署意外关闭
DNS rebinding防护。

远程部署应将该ASGI入口作为独立后端服务；当前Streamlit Community Cloud页面
不会自动把本机8001端口公开到互联网。加入用户认证和持久化数据库前，不应开放
个人学习资源或写操作。

## Public Demo Guard

`streamlit_app.py`部署入口默认开启服务端演示保护：每个匿名访客每天最多发起
3个实时任务，全站每天最多执行30次真实模型调用。一次多步Agent任务只消耗一个
访客任务额度，但内部每次模型调用都会计入全站额度。相同访客重复提交完全相同的
Prompt时优先读取SQLite缓存；缓存按访客哈希隔离，避免个性化结果跨用户复用。

可通过Streamlit Secrets或环境变量调整：

```text
DEMO_GUARD_ENABLED=true
DEMO_LIVE_ENABLED=true
DEMO_VISITOR_DAILY_LIMIT=3
DEMO_GLOBAL_DAILY_LIMIT=30
DEMO_GUARD_DB_PATH=/tmp/nlp_rag_demo_guard.sqlite3
```

将`DEMO_LIVE_ENABLED=false`可立即暂停新的付费调用。当前SQLite计数适合单实例
作品演示；Community Cloud休眠、重建或迁移机器后计数可能重置。面向长期多用户
运行时，应将同一接口替换为Redis或托管数据库中的原子计数。

## Reflection Agent

执行Agent生成结果后，LangGraph将状态路由到独立的评测/反思Agent，检查目标
完成度、课程依据和工具可靠性。评测Agent只负责返回结构化结论和修改要求，不能
直接调用学习工具；执行Agent也不能自行判定最终通过。

```text
Learning Goal
    -> Executor Agent
    -> Reflection Agent
         | pass   -> Final Result
         | revise -> Feedback -> Executor Retry -> Re-review
```

默认最多反思重试一次。工具错误、空回答和未完成状态会在模型评审前被确定性
规则直接退回；模型返回的完成度、依据性或工具可靠性低于阈值时，即使文字结论
写成`pass`也会被改判为`revise`。达到重试上限后仍未通过时，接口返回
`needs_revision`，不会把结果标记为完成。
