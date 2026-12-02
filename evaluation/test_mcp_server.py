import json
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

from mcp import Client


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from mcp_server import build_mcp_server
from demo_guard import reset_current_visitor, set_current_visitor
from personal_library.store import get_personal_library
from shared.schemas import ChunkItem


class PublicCourseMCPServerTest(unittest.IsolatedAsyncioTestCase):
    async def test_anonymous_client_discovers_only_public_course_tools(self):
        server = build_mcp_server()

        async with Client(server) as client:
            result = await client.list_tools()

        self.assertEqual(
            {
                "answer_course_question",
                "compare_course_concepts",
                "generate_learning_path",
                "generate_practice",
            },
            {tool.name for tool in result.tools},
        )

    async def test_client_can_call_real_learning_path_tool(self):
        server = build_mcp_server()

        async with Client(server) as client:
            result = await client.call_tool(
                "generate_learning_path",
                {"target_entity": "Word2Vec"},
            )

        self.assertFalse(result.is_error)
        self.assertEqual("Word2Vec", result.structured_content["target"])
        self.assertIn("Word2Vec", result.structured_content["path"])

    async def test_public_question_tool_never_reads_personal_library(self):
        visitor_token = set_current_visitor("mcp-public-isolation-test")
        library = get_personal_library()
        document = library.add_document(
            "private-notes.pdf",
            [
                ChunkItem(
                    chunk_id="upload_c0",
                    text="独家私人暗号 独家私人暗号 Word2Vec",
                    source="private-notes.pdf",
                    page=1,
                )
            ],
        )
        self.addAsyncCleanup(library.delete_document, document["document_id"])
        self.addAsyncCleanup(reset_current_visitor, visitor_token)
        server = build_mcp_server()

        with patch(
            "graph_rag.pipeline.call_ecnu_gpt",
            return_value="依据公共课程资料回答。",
        ):
            async with Client(server) as client:
                result = await client.call_tool(
                    "answer_course_question",
                    {"question": "独家私人暗号 Word2Vec"},
                )

        self.assertFalse(result.is_error)
        self.assertTrue(result.structured_content["evidence_items"])
        self.assertTrue(
            all(
                item["library_scope"] == "course"
                for item in result.structured_content["evidence_items"]
            )
        )

    async def test_public_compare_and_quiz_prompts_exclude_personal_notes(self):
        visitor_token = set_current_visitor("mcp-public-generation-isolation")
        library = get_personal_library()
        document = library.add_document(
            "private-generation-notes.pdf",
            [
                ChunkItem(
                    chunk_id="private_generation_c0",
                    text="PRIVATE-MCP-ONLY Word2Vec CBOW",
                    source="private-generation-notes.pdf",
                    page=1,
                )
            ],
        )
        self.addAsyncCleanup(library.delete_document, document["document_id"])
        self.addAsyncCleanup(reset_current_visitor, visitor_token)
        prompts = []

        def compare_answer(prompt):
            prompts.append(prompt)
            return "Word2Vec包含CBOW训练架构。"

        def quiz_answer(prompt):
            prompts.append(prompt)
            return json.dumps(
                {
                    "questions": [
                        {
                            "id": 1,
                            "type": "short_answer",
                            "question": "CBOW如何训练？",
                            "options": None,
                            "answer": "使用上下文预测中心词。",
                            "explanation": "考查CBOW训练目标。",
                            "source_chunk_ids": [],
                        }
                    ]
                },
                ensure_ascii=False,
            )

        server = build_mcp_server()
        with patch("concept_compare.call_ecnu_gpt", side_effect=compare_answer), patch(
            "quiz_gen.call_ecnu_gpt",
            side_effect=quiz_answer,
        ):
            async with Client(server) as client:
                compare_result = await client.call_tool(
                    "compare_course_concepts",
                    {"concept_a": "Word2Vec", "concept_b": "CBOW"},
                )
                quiz_result = await client.call_tool(
                    "generate_practice",
                    {"concept": "Word2Vec", "num_questions": 1},
                )

        self.assertFalse(compare_result.is_error)
        self.assertFalse(quiz_result.is_error)
        question = quiz_result.structured_content["questions"][0]
        self.assertEqual("CBOW如何训练？", question["question"])
        self.assertNotIn("answer", question)
        self.assertNotIn("explanation", question)
        self.assertEqual(2, len(prompts))
        self.assertTrue(all("PRIVATE-MCP-ONLY" not in prompt for prompt in prompts))
        self.assertTrue(
            all(
                not source.startswith("personal_")
                for source in compare_result.structured_content["source_chunk_ids"]
            )
        )

    async def test_course_catalog_resource_lists_the_seven_fixed_documents(self):
        server = build_mcp_server()

        async with Client(server) as client:
            resources = await client.list_resources()
            result = await client.read_resource("course://catalog")

        self.assertIn("course://catalog", {str(item.uri) for item in resources.resources})
        catalog = json.loads(result.contents[0].text)
        self.assertEqual(7, catalog["document_count"])
        self.assertEqual(7, len(catalog["documents"]))

    async def test_concept_resource_combines_graph_relations_and_course_evidence(self):
        server = build_mcp_server()

        async with Client(server) as client:
            templates = await client.list_resource_templates()
            result = await client.read_resource("course://concept/Word2Vec")

        self.assertIn(
            "course://concept/{concept_name}",
            {str(item.uri_template) for item in templates.resource_templates},
        )
        concept = json.loads(result.contents[0].text)
        self.assertEqual("Word2Vec", concept["entity"]["name"])
        self.assertTrue(concept["relations"])
        self.assertTrue(concept["evidence"])
        self.assertTrue(all(item["source"] for item in concept["evidence"]))

    async def test_evidence_resource_returns_a_traceable_course_chunk(self):
        server = build_mcp_server()

        async with Client(server) as client:
            concept_result = await client.read_resource("course://concept/Word2Vec")
            concept = json.loads(concept_result.contents[0].text)
            chunk_id = concept["evidence"][0]["chunk_id"]
            evidence_result = await client.read_resource(
                f"course://evidence/{chunk_id}"
            )

        evidence = json.loads(evidence_result.contents[0].text)
        self.assertEqual(chunk_id, evidence["chunk_id"])
        self.assertEqual("course", evidence["library_scope"])
        self.assertTrue(evidence["source"])
        self.assertTrue(evidence["text"])

    async def test_guided_learning_prompts_are_user_selectable_templates(self):
        server = build_mcp_server()

        async with Client(server) as client:
            prompts = await client.list_prompts()
            guided = await client.get_prompt(
                "guided_learning",
                {"goal": "理解Word2Vec"},
            )

        self.assertEqual(
            {"guided_learning", "diagnose_and_plan"},
            {prompt.name for prompt in prompts.prompts},
        )
        self.assertIn("理解Word2Vec", guided.messages[0].content.text)
        self.assertIn("证据", guided.messages[0].content.text)

    async def test_remote_entrypoint_exposes_streamable_http_mcp_route(self):
        from mcp_server.app import app

        self.assertIn("/mcp", {route.path for route in app.routes})

    async def test_remote_transport_requires_configured_host_allowlist(self):
        from mcp_server.transport import transport_security_from_env

        with patch.dict(
            "os.environ",
            {
                "MCP_ALLOWED_HOSTS": "mcp.example.com,api.example.com",
                "MCP_ALLOWED_ORIGINS": "https://client.example.com",
            },
            clear=False,
        ):
            settings = transport_security_from_env()

        self.assertTrue(settings.enable_dns_rebinding_protection)
        self.assertEqual(
            ["mcp.example.com", "api.example.com"],
            settings.allowed_hosts,
        )
        self.assertEqual(
            ["https://client.example.com"],
            settings.allowed_origins,
        )


if __name__ == "__main__":
    unittest.main()
