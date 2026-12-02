import unittest
from types import SimpleNamespace

import financial_retrieval as fr

AVAILABLE = range(2016, 2026)


class TestParseQueryYears(unittest.TestCase):
    def check(self, query, expected):
        self.assertEqual(fr.parse_query_years(query, AVAILABLE), expected, query)

    def test_explicit_years(self):
        self.check("What was R&D expense in 2016?", [2016])
        self.check("FY2016 vs FY2018", [2016, 2018])
        self.check("compare '19 and '21 iPhone sales", [2019, 2021])

    def test_ranges(self):
        self.check("R&D spend FY21-FY23", [2021, 2022, 2023])
        self.check("between 2019 and 2021 margins", [2019, 2020, 2021])
        self.check("from 2018 to 2020 cash", [2018, 2019, 2020])

    def test_relative_years_use_latest_indexed_year(self):
        self.check("How did revenue change over the last three years?", [2023, 2024, 2025])
        self.check("since 2022 buybacks", [2022, 2023, 2024, 2025])
        self.check("year over year services growth", [2024, 2025])

    def test_numbers_that_are_not_years(self):
        self.check("Total net sales of 416,161 million", [])
        self.check("Item 7 risks", [])


class TestAnnotateTableYears(unittest.TestCase):
    def test_rows_get_year_labels(self):
        text = "\n".join([
            "Years ended",
            "September 24,  September 26,  September 27,",
            "2016  2015  2014",
            "Net sales  $  215,639  $  233,715  $  182,795",
            "Research and development  10,045  8,067  6,041",
            "Other income/(expense), net  (321)  269  (565)",
        ])
        out = fr.annotate_table_years(text)
        self.assertIn("[FY2016: 215,639 | FY2015: 233,715 | FY2014: 182,795]", out.replace("$ ", "").replace("$", ""))
        self.assertIn("[FY2016: 10,045 | FY2015: 8,067 | FY2014: 6,041]", out)
        self.assertIn("FY2016: (321)", out)

    def test_header_without_space_after_comma(self):
        out = fr.annotate_table_years("September 27,2025 September 28,2024\nServices 82,314 71,050")
        self.assertIn("[FY2025: 82,314 | FY2024: 71,050]", out)

    def test_prose_is_untouched(self):
        text = "In 2025 and 2024 the Company grew.\nNet sales increased 6% to $416 billion."
        self.assertEqual(fr.annotate_table_years(text), text)


def node(fy, text=""):
    return SimpleNamespace(metadata={"fiscal_year": str(fy)}, get_content=lambda: text)


class TestYearBalancedSelection(unittest.TestCase):
    def test_missing_year_is_added(self):
        ranked = [node(2023), node(2023), node(2023), node(2021), node(2022)]
        picked = fr.year_balanced_selection(ranked, [2021, 2022, 2023], k=3)
        self.assertEqual(sorted(int(n.metadata["fiscal_year"]) for n in picked), [2021, 2022, 2023])

    def test_table_columns_count_as_coverage(self):
        ranked = [node(2023, "R&D [FY2023: 29,915 | FY2022: 26,251 | FY2021: 21,914]"), node(2016), node(2017)]
        picked = fr.year_balanced_selection(ranked, [2021, 2022, 2023], k=3)
        self.assertEqual(len(picked), 3)
        self.assertIs(picked[0], ranked[0])

    def test_no_years_keeps_top_k(self):
        ranked = [node(2020), node(2021), node(2022), node(2023)]
        self.assertEqual(fr.year_balanced_selection(ranked, [], k=3), ranked[:3])


class TestPrepareNodes(unittest.TestCase):
    def test_bookkeeping_metadata_is_not_embedded(self):
        n = SimpleNamespace(metadata={"fiscal_year": "2025", "file_sha256": "ab" * 32, "source_aliases_json": "[]",
                                      "page_number": 3, "file_name": "a.pdf"})
        fr.prepare_nodes([n])
        self.assertIn("file_sha256", n.excluded_embed_metadata_keys)
        self.assertIn("file_name", n.excluded_embed_metadata_keys)
        self.assertNotIn("fiscal_year", n.excluded_embed_metadata_keys)
        self.assertNotIn("file_name", n.excluded_llm_metadata_keys)


class TestCollapseRepeatedPassages(unittest.TestCase):
    TEXT = "the maximum length of time over which the company is hedging its exposure to variability in future cash flows for term debt is eighteen years"

    def test_keeps_latest_copy_for_undated_question(self):
        ranked = [node(2023, self.TEXT), node(2025, self.TEXT), node(2024, "iphone net sales increased due to higher sales of pro models")]
        picked = fr.year_balanced_selection(ranked, [], k=3)
        self.assertEqual([n.metadata["fiscal_year"] for n in picked], ["2025", "2024"])

    def test_keeps_requested_year_copy(self):
        ranked = [node(2025, self.TEXT), node(2023, self.TEXT)]
        picked = fr.collapse_repeated_passages(ranked, [2023])
        self.assertEqual([n.metadata["fiscal_year"] for n in picked], ["2023"])


if __name__ == "__main__":
    unittest.main()
