import unittest
from unittest.mock import patch
from rag_engine import split_text, ingest, KnowledgeIndex, answer_question, NO_EVIDENCE, extract_pages
from io import BytesIO
from pypdf import PdfWriter

class TestEngine(unittest.TestCase):
    def setUp(self):
        self.docs=[("access.txt",b"Privileged access is reviewed every 90 days. The system owner approves access."),
                   ("leave.txt",b"Annual leave requests require approval from the reporting manager.")]
        chunks,_=ingest(self.docs)
        self.index=KnowledgeIndex(chunks)
    def test_chunk_overlap(self):
        self.assertEqual(list(split_text("a b c d e f",4,1)),["a b c d","d e f"])
    def test_invalid_overlap(self):
        with self.assertRaises(ValueError): list(split_text("a",3,3))
    def test_empty_document(self):
        with self.assertRaises(ValueError): ingest([("empty.txt",b"")])
    def test_unknown_format(self):
        with self.assertRaises(ValueError): extract_pages("bad.bin",b"123")
    def test_blank_pdf(self):
        writer=PdfWriter();writer.add_blank_page(width=100,height=100);buf=BytesIO();writer.write(buf)
        with self.assertRaises(ValueError): ingest([("blank.pdf",buf.getvalue())])
    def test_top_retrieval(self):
        self.assertEqual(self.index.search("Who approves annual leave?")[0]["filename"],"leave.txt")
    def test_abstain(self):
        self.assertEqual(answer_question(self.index,"Capital of Japan?")["answer"],NO_EVIDENCE)
    def test_evidence_marker(self):
        self.assertIn("[S1]",answer_question(self.index,"How often is privileged access reviewed?")["answer"])
    @patch("rag_engine.generate_ollama",return_value="Every 90 days [S1].")
    def test_rag_valid_marker_mock(self,mock):
        result=answer_question(self.index,"How often is privileged access reviewed?",mode="rag")
        self.assertEqual(result["mode"],"rag");self.assertEqual(result["warnings"],[]);mock.assert_called_once()
    @patch("rag_engine.generate_ollama",return_value="Unknown [S99].")
    def test_rag_bad_marker_mock(self,mock):
        result=answer_question(self.index,"How often is privileged access reviewed?",mode="rag")
        self.assertTrue(result["warnings"])

if __name__=="__main__": unittest.main()
