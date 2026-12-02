import unittest
from types import SimpleNamespace

import retrieval_policy as rp


class TestClassify(unittest.TestCase):
    def kind(self, q, years=()):
        return rp.classify(q, years).kind

    def test_question_types(self):
        self.assertEqual(self.kind("What was R&D expense in fiscal 2016?", [2016]), rp.KIND_LOOKUP)
        self.assertEqual(self.kind("Compare R&D across FY21, FY22 and FY23", [2021, 2022, 2023]), rp.KIND_MULTI_YEAR)
        self.assertEqual(self.kind("How did services revenue change year over year?"), rp.KIND_MULTI_YEAR)
        self.assertEqual(self.kind("How does the hedging strategy relate to currency risk?"), rp.KIND_ANALYTICAL)
        self.assertEqual(self.kind("Which courts have jurisdiction over award disputes?"), rp.KIND_NARRATIVE)


class TestPlans(unittest.TestCase):
    def test_thesis_mode_reproduces_preset(self):
        plan = rp.plan_retrieval("anything", [2023], mode=rp.MODE_THESIS, thesis_preset="CFG-2")
        self.assertEqual((plan.top_k, plan.candidate_k, plan.use_bm25, plan.use_reranker), (5, 5, True, False))
        self.assertFalse(plan.year_scope or plan.balance_years or plan.collapse_repeats or plan.clean_bm25)
        self.assertEqual(plan.section_weights, {})
        self.assertEqual(plan.answer_style, "")

    def test_thesis_lite_uses_small_hyde(self):
        plan = rp.plan_retrieval("q", [], mode=rp.MODE_THESIS, thesis_preset="CFG-4-LITE")
        self.assertEqual(plan.hyde, rp.HYDE_DECOUPLED)

    def test_adaptive_multi_year_widens_context(self):
        plan = rp.plan_retrieval("Compare R&D across FY21, FY22 and FY23", [2021, 2022, 2023])
        self.assertEqual(plan.top_k, 4)
        self.assertTrue(plan.balance_years and plan.use_reranker and plan.use_bm25)

    def test_adaptive_analytical_only_uses_hyde_when_allowed(self):
        q = "Why did gross margin change?"
        self.assertEqual(rp.plan_retrieval(q, []).hyde, rp.HYDE_OFF)
        self.assertEqual(rp.plan_retrieval(q, [], allow_hyde=True, hyde_small_model=True).hyde, rp.HYDE_DECOUPLED)

    def test_lookup_keeps_thesis_k(self):
        self.assertEqual(rp.plan_retrieval("What were total net sales in 2025?", [2025]).top_k, 3)

    def test_manual_follows_sidebar(self):
        plan = rp.plan_retrieval("q", [], mode=rp.MODE_MANUAL, manual={"top_k": 7, "candidate_k": 30, "use_bm25": True,
                                                                     "use_reranker": False, "year_scope": False})
        self.assertEqual((plan.top_k, plan.candidate_k, plan.use_reranker, plan.year_scope), (7, 30, False, False))

    def test_profiles_change_style_and_sections(self):
        exec_plan = rp.plan_retrieval("What drove growth?", [], profile_id="executive")
        self.assertIn("summary", exec_plan.answer_style)
        self.assertIn("7", exec_plan.section_weights)
        self.assertEqual(rp.plan_retrieval("q", [], profile_id="nope").profile_id, rp.DEFAULT_PROFILE)


def scored(score, section):
    return SimpleNamespace(score=score, node=SimpleNamespace(metadata={"section_label": section}))


class TestSectionWeights(unittest.TestCase):
    def test_close_candidates_reorder_by_profile(self):
        ranked = [scored(5.0, "Item 1A. Risk Factors"), scored(4.9, "Item 8. Financial Statements"), scored(-3.0, "Item 2")]
        out = rp.apply_section_weights(ranked, {"8": 1.0})
        self.assertEqual(out[0].node.metadata["section_label"], "Item 8. Financial Statements")

    def test_much_better_match_is_not_overridden(self):
        ranked = [scored(9.0, "Item 1A. Risk Factors"), scored(1.0, "Item 8. Financial Statements"), scored(0.5, "Item 2")]
        out = rp.apply_section_weights(ranked, {"8": 1.0})
        self.assertEqual(out[0].node.metadata["section_label"], "Item 1A. Risk Factors")

    def test_section_item(self):
        self.assertEqual(rp.section_item("Item 7A. Quantitative and Qualitative"), "7A")
        self.assertEqual(rp.section_item(""), "")


if __name__ == "__main__":
    unittest.main()
