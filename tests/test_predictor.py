import os
import py_compile
import sys
import unittest
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from predictor_engine import JobFamilyPredictor


class TestITJobFitSystem(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model_path = ROOT_DIR / "job_family_classifier_g3a.pkl"
        assert cls.model_path.exists(), f"找不到模型檔案: {cls.model_path}"
        cls.predictor = JobFamilyPredictor(str(cls.model_path))

    def test_python_files_compile(self):
        for fname in ["app.py", "predictor_engine.py", "llm_advisor.py"]:
            fpath = ROOT_DIR / fname
            if fpath.exists():
                py_compile.compile(str(fpath), doraise=True)

    def test_prediction_schema_and_probabilities(self):
        out = self.predictor.predict(["cert_PMP"], ["project management", "python"])
        self.assertIn("top_job_family", out)
        self.assertIn("rankings", out)
        rankings = out["rankings"]
        self.assertEqual(len(rankings), 6, "應輸出 6 大 IT 職務家族機率")

        probs = [float(r["probability"]) for r in rankings]
        self.assertAlmostEqual(sum(probs), 1.0, places=3, msg="6 類機率總和應為 1.0")
        self.assertEqual(probs, sorted(probs, reverse=True), "rankings 應依機率由高到低排序")
        self.assertEqual(out["top_job_family"], rankings[0]["job_family"])

    def test_unknown_inputs_do_not_crash(self):
        out = self.predictor.predict(["cert_NON_EXISTENT"], ["unknown_skill_xyz"])
        self.assertIn("top_job_family", out)
        self.assertEqual(len(out["rankings"]), 6)


class TestDemoPresets(unittest.TestCase):
    """驗證 app.py 所有 Demo 快速範例選項皆 100% 命中 step8_ui_catalog.json，避免靜默漏選。"""

    def test_all_demo_presets_match_catalog(self):
        import ast
        import json

        base_dir = Path(__file__).resolve().parent.parent
        catalog = json.loads((base_dir / "step8_ui_catalog.json").read_text(encoding="utf-8"))
        certs_pool = {
            c[5:].lower()
            for c in catalog.get("certs_and_stds_priority", [])
            if str(c).startswith("cert_")
        }
        stds_pool = {
            c[4:].lower()
            for c in catalog.get("certs_and_stds_priority", [])
            if str(c).startswith("std_")
        }
        skills_pool = {str(s).lower() for s in catalog.get("skills_supporting", [])}

        tree = ast.parse((base_dir / "app.py").read_text(encoding="utf-8"))
        preset_calls = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                on_click = next((kw.value for kw in node.keywords if kw.arg == "on_click"), None)
                args_kw = next((kw.value for kw in node.keywords if kw.arg == "args"), None)
                if isinstance(on_click, ast.Name) and on_click.id == "_apply_demo_preset" and args_kw is not None:
                    preset_calls.append(ast.literal_eval(args_kw))

        self.assertGreaterEqual(len(preset_calls), 3, "應至少偵測到 3 組 Demo Preset")
        for certs, stds, skills in preset_calls:
            for c in certs:
                self.assertIn(c.lower(), certs_pool, f"Demo Preset 證照未命中目錄：{c}")
            for s in stds:
                self.assertIn(s.lower(), stds_pool, f"Demo Preset 框架未命中目錄：{s}")
            for sk in skills:
                self.assertIn(sk.lower(), skills_pool, f"Demo Preset 技能未命中目錄：{sk}")


    def test_explain_prediction_and_what_if(self):
        exp = self.predictor.explain_prediction(
            ["cert_AWS", "cert_CKA_K8s"],
            ["aws", "kubernetes", "docker", "terraform", "python"],
            top_k=5,
            what_if_n=3,
        )
        self.assertIn("target_family", exp)
        self.assertGreater(len(exp["positive_drivers"]), 0)
        self.assertLessEqual(len(exp["what_if_scenarios"]), 3)
        for item in exp["what_if_scenarios"]:
            self.assertIn("delta_pct", item)
            self.assertGreaterEqual(item["new_prob_pct"], 0.0)
            self.assertLessEqual(item["new_prob_pct"], 100.0)


if __name__ == "__main__":
    unittest.main()
