import pytest
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

from app.errors import LLMUnavailableError
from app.generation import ExtractiveGenerator, GroundingValidator, LLMGenerator
from app.generation.grounding import normalize_llm_text, passage_lines, split_sentences
from app.generation.prompts import REFUSAL

PASSAGES = [
    "The Eiffel Tower is located in Paris. It was completed in 1889 for the World's Fair.",
    "The tower is 330 metres tall and is made of wrought iron.",
]


class TestGroundingValidator:
    @pytest.fixture
    def validator(self, embeddings):
        return GroundingValidator(embeddings, support_threshold=0.5, min_grounding_score=0.6)

    def test_supported_answer_is_grounded(self, validator):
        answer = (
            "The Eiffel Tower is located in Paris [1]. It is 330 metres tall and made of wrought iron [2]."
        )
        result = validator.validate(answer, PASSAGES)
        assert result.is_grounded and result.score == 1.0

    def test_fabricated_answer_is_rejected(self, validator):
        answer = "Quantum computers use qubits for superposition. Bitcoin mining consumes enormous energy."
        result = validator.validate(answer, PASSAGES)
        assert not result.is_grounded
        assert len(result.unsupported_sentences) == 2

    def test_invented_number_is_caught(self, validator):
        # Same wording as the source but the year is wrong - embeddings alone would miss this.
        result = validator.validate("The Eiffel Tower was completed in 1925 for the World's Fair.", PASSAGES)
        assert result.unsupported_sentences == [
            "The Eiffel Tower was completed in 1925 for the World's Fair."
        ]

    def test_invented_name_is_caught(self, validator):
        # On-topic (so embedding similarity is high) but the person is made up.
        sentence = "The Eiffel Tower in Paris was designed by Elon Musk."
        assert validator.validate(sentence, PASSAGES).unsupported_sentences == [sentence]

    def test_names_that_appear_in_sources_are_fine(self, validator):
        result = validator.validate("The tower stands in Paris and was built for the World's Fair.", PASSAGES)
        assert result.is_grounded and result.unsupported_sentences == []

    def test_refusal_counts_as_grounded(self, validator):
        assert validator.validate(REFUSAL, PASSAGES).is_grounded

    def test_partial_hallucination_lowers_score(self, validator):
        answer = (
            "The Eiffel Tower is located in Paris. It is 330 metres tall and made of wrought iron. "
            "Napoleon personally designed the elevators."
        )
        result = validator.validate(answer, PASSAGES)
        assert result.score == pytest.approx(2 / 3, abs=0.01)
        assert "Napoleon" in result.unsupported_sentences[0]

    def test_citations_are_stripped_before_checking(self):
        assert split_sentences("Paris is big [1][2]. Yes [3].") == ["Paris is big .", "Yes ."]


# A resume-style chunk: one fact per line, bullets, no full stops.
RESUME_CHUNK = """Achievements
• Solved 200+ DSA problems across Leetcode and other platforms, top 25% global ranking
• Level 3 certification in e-Yantra Robotics Competition at IIT Bombay
Technical Skills
Languages: Python, C++, SQL, Bash, XML
Backend & APIs: FastAPI, REST API design, LangChain, FAISS, Firebase
Quality & DevOps: pytest, Docker, Git/GitHub, CI/CD, code review
Cloud & Data: AWS (EC2, S3), MySQL, vector stores
ML & Systems: PyTorch, OpenCV, NumPy, ROS2, Gazebo, Linux"""


class TestListStyleDocuments:
    """Regression: correct answers about a real resume were rejected (cosine 0.48 vs whole chunk)."""

    def test_passage_lines_strips_bullets_and_headings(self):
        lines = passage_lines("## Skills\n• Python and C++\n  ◦ SQL, Bash\n\n- Docker")
        assert lines == ["Python and C++", "SQL, Bash", "Docker"]

    def test_correct_answer_about_a_list_is_grounded(self, embeddings):
        validator = GroundingValidator(embeddings, support_threshold=0.55, min_grounding_score=0.6)
        result = validator.validate("The languages are Python, C++, SQL, Bash, XML [1].", [RESUME_CHUNK])
        assert result.is_grounded, result.unsupported_sentences

    def test_fact_packed_into_one_line_is_grounded(self, embeddings):
        # Regression: "The CGPA is 7.91." scored 0.49 against the whole line (real MiniLM).
        line = (
            "Education\nNational Institute of Technology, Hamirpur Himachal Pradesh, India\n"
            "M.Tech + B.Tech (Dual Degree) – Computer Science and Engineering; CGPA: 7.91 2022 – 2027\n"
            "◦ Courses: Database Management Systems, Operating Systems, Computer Networks, Data Structures"
        )
        validator = GroundingValidator(embeddings, support_threshold=0.55, min_grounding_score=0.6)
        assert validator.validate("The CGPA is 7.91 [1].", [line]).is_grounded
        assert not validator.validate("The CGPA is 9.5 [1].", [line]).is_grounded  # number check still bites

    def test_invented_facts_about_a_list_are_still_caught(self, embeddings):
        validator = GroundingValidator(embeddings, support_threshold=0.55, min_grounding_score=0.6)
        for invented in [
            "The languages are Python, C++, SQL, Bash, Rust [1].",  # invented name
            "He solved 900+ DSA problems across Leetcode and other platforms [1].",  # invented number
        ]:
            assert not validator.validate(invented, [RESUME_CHUNK]).is_grounded, invented


class TestNormalizeLLMText:
    """Real strings returned by gpt-oss-120b during evaluation."""

    @pytest.mark.parametrize(
        "raw, clean",
        [
            ("a maximum payload of 180 kg【1】.", "a maximum payload of 180 kg[1]."),
            ("certified to ISO 3691‑4 for trucks【1】.", "certified to ISO 3691-4 for trucks[1]."),
            ("within 1 hour【3†L4-L6】.", "within 1 hour[3]."),
            ("  plain answer [2].  ", "plain answer [2]."),
        ],
    )
    def test_normalizes_typographic_unicode(self, raw, clean):
        assert normalize_llm_text(raw) == clean

    def test_fancy_citation_no_longer_looks_like_an_invented_number(self, embeddings):
        # Before the fix, the "1" inside 【1】 counted as a number missing from the sources.
        validator = GroundingValidator(embeddings, support_threshold=0.5)
        raw = "The tower is 330 metres tall and is made of wrought iron【1】."
        gen = LLMGenerator(RunnableLambda(lambda _: AIMessage(content=raw)))
        assert validator.validate(gen.generate("How tall?", PASSAGES), PASSAGES).is_grounded


class TestLLMGenerator:
    def test_grounded_prompt_contains_numbered_context(self):
        seen = {}

        def fake_llm(prompt_value):
            seen["messages"] = prompt_value.to_messages()
            return AIMessage(content="  It is in Paris [1].  ")

        gen = LLMGenerator(RunnableLambda(fake_llm))
        answer = gen.generate("Where is the tower?", PASSAGES)

        assert answer == "It is in Paris [1]."  # output stripped
        system, human = seen["messages"][0].content, seen["messages"][1].content
        assert "ONLY" in system and REFUSAL in system
        assert "[1] The Eiffel Tower" in human and "[2] The tower is 330" in human
        assert "Where is the tower?" in human

    def test_baseline_gets_no_context(self):
        seen = {}

        def fake_llm(prompt_value):
            seen["text"] = prompt_value.to_string()
            return AIMessage(content="answer")

        LLMGenerator(RunnableLambda(fake_llm)).generate_without_context("Where is the tower?")
        assert "Eiffel" not in seen["text"]

    def test_works_with_a_langchain_chat_model(self):
        gen = LLMGenerator(FakeListChatModel(responses=["Paris [1]."]))
        assert gen.generate("q", PASSAGES) == "Paris [1]."

    def test_llm_failure_becomes_503_error(self):
        def broken(_):
            raise ConnectionError("network down")

        with pytest.raises(LLMUnavailableError) as exc:
            LLMGenerator(RunnableLambda(broken)).generate("q", PASSAGES)
        assert exc.value.status_code == 503


class TestExtractiveGenerator:
    def test_returns_most_relevant_sentence_with_citation(self, embeddings):
        answer = ExtractiveGenerator(embeddings, max_sentences=1).generate(
            "How tall is the tower in metres?", PASSAGES
        )
        assert answer == "The tower is 330 metres tall and is made of wrought iron. [2]"

    def test_refuses_when_nothing_is_similar(self, embeddings):
        assert ExtractiveGenerator(embeddings).generate("chocolate cake recipe", PASSAGES) == REFUSAL
