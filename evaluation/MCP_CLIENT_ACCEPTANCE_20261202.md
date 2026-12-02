# MCP external client acceptance — 2026-12-02

Client: installed Codex CLI, ephemeral read-only session, default model.
Server: local Streamable HTTP endpoint http://127.0.0.1:8001/mcp.
Task: explain Word2Vec/CBOW with course citations, then generate exactly two
practice questions without displaying answers.

Observed: client discovered tools and selected generate_practice with
num_questions=2 and include_answers=false, plus answer_course_question.
Both calls were rejected by client policy: "MCP tool call requires approval,
but approval policy is never". No course model results were obtained.
End-to-end learning task: BLOCKED by approval, not passed.

Implemented: practice response omits answer/explanation by default, supports
explicit teacher output with include_answers=true, bounds question count 1–5.
MCP regression tests: 10 passed. Model output in these tests is mocked;
this does not demonstrate real model answer quality or citation accuracy.

Next: open a new interactive Codex chat with nlp-course configured, keep the
local server running, approve the tool calls, and inspect the resulting
citations and two questions. Public deployment has not been performed.
