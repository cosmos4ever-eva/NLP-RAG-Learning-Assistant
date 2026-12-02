"""Model Context Protocol adapter over the existing learning modules."""

import json
from typing import Any, Literal

from mcp.server import MCPServer

from concept_compare import CompareRequest, compare_concepts_with_scope
from graph_rag.pipeline import answer_question
from knowledge_graph.graph import get_kg
from learning_path import LearningPathRequest, get_learning_path
from parsing.parser import list_course_files
from quiz_gen import generate_quiz_with_scope
from shared.schemas import QuizRequest
from vector_search.retriever import ensure_fixed_course_index, get_retriever


def build_mcp_server() -> MCPServer:
    """Create the anonymous, public-course MCP server.

    Private learning analytics and write operations deliberately stay outside
    this interface until the application has authenticated, persistent users.
    """

    server = MCPServer(
        name="nlp-course-learning-assistant",
        title="NLP课程学习助手",
        description="基于固定课程资料和知识图谱的可溯源学习工具。",
        instructions=(
            "仅使用课程证据回答；证据不足时应明确说明无法从当前课程资料确认。"
            "固定教学规则：生成练习时默认只展示题干、选项和课程引用，"
            "不得提前展示、暗示或自行补写参考答案与解析，"
            "不需要用户额外要求隐藏答案。调用generate_practice时保持"
            "include_answers=false；只有用户明确要求参考答案或教师版材料时"
            "才可设为true。学生提交作答后可针对其作答提供反馈。"
        ),
        version="1.0.0",
    )
    @server.resource(
        "course://catalog",
        name="course_catalog",
        title="公共课程资料目录",
        description="列出学习助手固定提供的公共NLP课件。",
        mime_type="application/json",
    )
    def course_catalog() -> str:
        files = list_course_files()
        return json.dumps(
            {
                "document_count": len(files),
                "documents": [
                    {"filename": path.name, "size_bytes": path.stat().st_size}
                    for path in files
                ],
            },
            ensure_ascii=False,
        )

    @server.resource(
        "course://concept/{concept_name}",
        name="course_concept",
        title="课程概念证据与图关系",
        description="读取指定NLP概念的图谱关系和相关课件证据。",
        mime_type="application/json",
    )
    def course_concept(concept_name: str) -> str:
        kg = get_kg()
        entity = kg.get_entity(concept_name)
        if entity is None:
            raise ValueError(f"课程知识图谱中不存在概念：{concept_name}")

        ensure_fixed_course_index()
        results = get_retriever().search(concept_name, top_k=3)
        payload = {
            "entity": entity,
            "relations": kg.get_neighbors(concept_name, depth=1),
            "prerequisites": kg.get_prerequisites(concept_name),
            "follow_ups": kg.get_follow_ups(concept_name),
            "evidence": [
                {
                    "chunk_id": item.chunk.chunk_id,
                    "source": item.chunk.source,
                    "page": item.chunk.page,
                    "excerpt": item.chunk.text,
                    "similarity": item.similarity,
                }
                for item in results
            ],
        }
        return json.dumps(payload, ensure_ascii=False)

    @server.resource(
        "course://evidence/{chunk_id}",
        name="course_evidence",
        title="可溯源课程证据片段",
        description="按证据ID读取公共课件中的原始文本片段与页码。",
        mime_type="application/json",
    )
    def course_evidence(chunk_id: str) -> str:
        ensure_fixed_course_index()
        chunk = next(
            (
                item
                for item in get_retriever().chunks
                if item.chunk_id == chunk_id and item.library_scope == "course"
            ),
            None,
        )
        if chunk is None:
            raise ValueError(f"公共课程证据不存在：{chunk_id}")
        return json.dumps(chunk.model_dump(), ensure_ascii=False)

    @server.prompt(
        name="guided_learning",
        title="引导式课程学习",
        description="按解释、证据、练习和下一步行动组织一个学习目标。",
    )
    def guided_learning(goal: str) -> str:
        return (
            f"请围绕学习目标“{goal}”组织一次引导式学习："
            "先用课程证据解释核心概念，再指出证据来源；"
            "随后给出一项检查理解的练习，但不要提前展示答案；"
            "最后建议一个明确的下一步学习行动。证据不足时请明确说明。"
        )

    @server.prompt(
        name="diagnose_and_plan",
        title="诊断并制定学习计划",
        description="根据学习表现识别薄弱点，并生成循序渐进的学习计划。",
    )
    def diagnose_and_plan(learning_evidence: str) -> str:
        return (
            "请根据以下学习表现进行诊断并制定计划：\n"
            f"{learning_evidence}\n"
            "区分已掌握内容、薄弱知识和缺失证据；按先修关系安排学习顺序，"
            "并为每一步提供可执行练习。"
        )

    @server.tool(
        name="answer_course_question",
        description="基于公共NLP课程资料和知识图谱回答问题，并返回证据来源。",
    )
    async def answer_course_question(question: str) -> dict[str, Any]:
        question = question.strip()
        if not question:
            raise ValueError("question不能为空。")
        return answer_question(
            question,
            top_k=3,
            depth=1,
            search_scope="course",
        )

    @server.tool(
        name="compare_course_concepts",
        description="比较两个相关或容易混淆的NLP课程概念。",
    )
    async def compare_course_concepts(
        concept_a: str,
        concept_b: str,
    ) -> dict[str, Any]:
        result = await compare_concepts_with_scope(
            CompareRequest(concept_a=concept_a, concept_b=concept_b),
            search_scope="course",
            record_activity=False,
        )
        return result.model_dump()

    @server.tool(
        name="generate_learning_path",
        description="根据课程知识图谱生成目标概念的前序学习路径。",
    )
    async def generate_learning_path(target_entity: str) -> dict[str, Any]:
        result = await get_learning_path(
            LearningPathRequest(target_entity=target_entity)
        )
        return result.model_dump()

    @server.tool(
        name="generate_practice",
        description=(
            "围绕指定课程概念生成有课程证据支持的练习题。"
            "默认只展示题目、选项与引用，不提前给答案或解析，也不自行补写答案。"
            "include_answers默认false，只有用户明确要求参考答案或教师版材料"
            "时才设为true；普通出题请求无需用户说明隐藏答案。"
        ),
    )
    async def generate_practice(
        concept: str,
        num_questions: int = 3,
        difficulty: Literal["easy", "medium", "hard"] = "medium",
        include_answers: bool = False,
    ) -> dict[str, Any]:
        if not 1 <= num_questions <= 5:
            raise ValueError("num_questions必须在1到5之间。")
        result = await generate_quiz_with_scope(
            QuizRequest(
                concept=concept,
                num_questions=num_questions,
                difficulty=difficulty,
            ),
            search_scope="course",
            record_activity=False,
        )
        payload = result.model_dump()
        if not include_answers:
            for question in payload["questions"]:
                question.pop("answer", None)
                question.pop("explanation", None)
        return payload

    return server
