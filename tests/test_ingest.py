
import fitz
from rag import ingest, retrieve
from langchain_core.documents import Document


def test_page_metadata():
    pdf = fitz.open()
    pdf.new_page().insert_text((72, 72), "Annual leave is 20 days.")

    chunks = ingest([("policy.pdf", pdf.tobytes())])
    pdf.close()

    assert chunks[0].metadata == {
        "source": "policy.pdf",
        "page": 1
    }

    assert "20 days" in chunks[0].page_content


def test_threshold():
    class FakeIndex:
        def similarity_search_with_score(self, question, k):
            return [
                (Document(page_content="relevant"), 0.2),
                (Document(page_content="boundary"), 1.5),
                (Document(page_content="irrelevant"), 1.8)
            ]

    # Test the default threshold of 1.5
    results = retrieve(FakeIndex(), "leave")

    assert len(results) == 2
    assert results[0][0].page_content == "relevant"
    assert results[1][0].page_content == "boundary"

    # Test a stricter threshold
    strict_results = retrieve(
        FakeIndex(), "leave", threshold=0.8
    )

    assert len(strict_results) == 1
    assert strict_results[0][0].page_content == "relevant"
