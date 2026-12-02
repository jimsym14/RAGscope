import unittest

from ui.evidence import document_title, figure_markup, parse_figure, source_location, verify_figure

STATEMENT = {
    "file_name": "Apple_10K_2016.pdf", "fiscal_year": "2016", "page_number": 42,
    "section_label": "Item 8. Financial Statements and Supplementary Data",
    "text": "CONSOLIDATED STATEMENTS OF OPERATIONS (In millions)\n"
            "Research and development  10,045  8,067  6,041 [FY2016: 10,045 | FY2015: 8,067 | FY2014: 6,041]\n"
            "Gross margin percentage 39.1% 40.1% 38.6%\n"
            "Diluted  $ 8.31  $ 9.22  $ 6.45",
}


class TestVerifyFigure(unittest.TestCase):
    def check(self, text):
        return verify_figure(parse_figure(text), [STATEMENT])

    def test_rounded_billions_match_table_in_millions(self):
        found = self.check("$10.0 billion")
        self.assertIsNotNone(found)
        self.assertEqual(found.stated, "10,045")
        self.assertIn("millions", found.note)

    def test_exact_millions(self):
        self.assertEqual(self.check("$10,045 million").note, "Same value. The source reports it in millions.")

    def test_percent_and_per_share(self):
        self.assertIsNotNone(self.check("39.1%"))
        self.assertIsNotNone(self.check("$8.31"))

    def test_wrong_figures_are_not_verified(self):
        self.assertIsNone(self.check("$10.5 billion"))   # outside rounding of 10,045
        self.assertIsNone(self.check("41.0%"))
        self.assertIsNone(self.check("$8.40"))

    def test_rounding_tolerance_follows_precision(self):
        self.assertIsNotNone(self.check("$10 billion"))    # ±0.5 billion
        self.assertIsNone(self.check("$10.00 billion"))    # ±5 million: 10,045 is outside


class TestMarkup(unittest.TestCase):
    def test_verified_figure_has_tick_and_slip(self):
        html = figure_markup("&#36;10.0 billion", "$10.0 billion", "amount", [STATEMENT])
        self.assertIn("is-verified", html)
        self.assertIn(">1</sup>", html)
        self.assertIn("<mark>10,045</mark>", html)
        self.assertIn("Apple 10-K 2016, Item 8, page 42", html)

    def test_unverified_figure_is_flagged(self):
        html = figure_markup("&#36;12.0 billion", "$12.0 billion", "amount", [STATEMENT])
        self.assertIn("is-unverified", html)
        self.assertIn("Not found in the sources shown", html)

    def test_streaming_figure_is_plain(self):
        self.assertEqual(figure_markup("5%", "5%", "percent", None), '<span class="fig" data-type="percent">5%</span>')

    def test_titles(self):
        self.assertEqual(document_title({"file_name": "Apple_10K_2016.pdf"}), "Apple 10-K 2016")
        self.assertEqual(document_title({"file_name": "board minutes.docx"}), "board minutes")
        self.assertEqual(source_location({"file_name": "notes.pdf", "fiscal_year": "2024", "page_number": 3}),
                         "notes (FY2024), page 3")


if __name__ == "__main__":
    unittest.main()
