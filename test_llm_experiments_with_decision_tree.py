import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import llm_experiments_with_decision_tree as experiment


class ExperimentTests(unittest.TestCase):
    def test_legacy_projection_preserves_conflicting_positives(self):
        labels = experiment.project({"Different life experience", "Annotator Error"})
        self.assertTrue({
            "Annotator Identity", "information", "noise", "Annotator Error",
            "either_emotion_plausible", "text_misses_information",
        }.issubset(labels))

    def test_reference_leaves_are_combined_for_legacy_evaluation(self):
        labels = experiment.project({"Reference to previous post"})
        self.assertIn("Missing external reference", labels)
        self.assertNotIn("Reference to previous post", experiment.LEGACY_METRICS)
        self.assertNotIn("Reference to unknown entity", experiment.LEGACY_METRICS)

    def test_load_actual_reference_files(self):
        for path in experiment.DEFAULT_INPUTS:
            items, annotations, legacy = experiment.load_reference(path)
            self.assertTrue(legacy)
            self.assertEqual(len(items), len(annotations))
            self.assertGreater(len(items), 10)

    def test_streamlit_multiple_annotators_share_one_prediction(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "labels.csv"
            columns = ["annotator", "text_id", "hidden_emo_text", "candidate_emotions",
                       *experiment.METRICS]
            with path.open("w", newline="") as file:
                writer = csv.DictWriter(file, fieldnames=columns)
                writer.writeheader()
                for annotator, leaf in (("a", "Different life experience"),
                                        ("b", "Difference in personality")):
                    row = dict.fromkeys(columns, "0")
                    row.update(annotator=annotator, text_id="1", hidden_emo_text="text",
                               candidate_emotions="['joy', 'anger']")
                    row[leaf] = "1"
                    writer.writerow(row)
            items, annotations, legacy = experiment.load_reference(path)
            self.assertFalse(legacy)
            self.assertEqual(len(items), 1)
            self.assertEqual(len(annotations), 2)
            _, summary = experiment.score({"1": experiment.project({"Different life experience"})},
                                          annotations, experiment.METRICS, experiment.LEAVES)
            self.assertEqual(summary["annotations_scored"], 2)
            self.assertEqual(summary["exact_match"], 0.5)

    def test_tree_follows_only_reachable_branches(self):
        item = {"id": "1", "text": "text", "candidates": ["joy", "anger"]}
        with patch.object(experiment, "ask", side_effect=["Noise", "No"]) as ask:
            labels = experiment.predict_tree("host", "model", item, 0, 42, [])
        self.assertEqual(ask.call_count, 2)
        self.assertEqual(labels, {"noise", "Annotator Error"})
        with patch.object(experiment, "ask", side_effect=["Information", ["Difference in personality"]]) as ask:
            labels = experiment.predict_tree("host", "model", item, 0, 42, [])
        self.assertEqual(ask.call_count, 2)
        self.assertEqual(ask.call_args.args[4], experiment.GROUPS["Annotator Identity"])
        self.assertIn("text_misses_information", labels)
        responses = ["Noise", "Yes", "No", ["Label uncertainty", "Temporal Ambiguity"],
                     ["Labels are similar"], ["At the same time"]]
        with patch.object(experiment, "ask", side_effect=responses) as ask:
            labels = experiment.predict_tree("host", "model", item, 0, 42, [])
        self.assertEqual(ask.call_count, 6)
        self.assertTrue({"Label uncertainty", "Temporal Ambiguity", "Labels are similar",
                         "At the same time"}.issubset(labels))

    def test_invalid_response_is_not_converted_to_a_label(self):
        item = {"id": "1", "text": "text", "candidates": ["joy", "anger"]}
        with patch.object(experiment, "http_json",
                          return_value={"message": {"content": '{"answer":"maybe"}'}}):
            trace = []
            with self.assertRaises(ValueError):
                experiment.ask("host", "model", item, "question", ["Yes", "No"], 0, 42, trace)
        self.assertEqual(len(trace), 1)

    def test_full_tree_precedes_every_tree_question_but_not_direct_baseline(self):
        item = {"id": "1", "text": "text", "candidates": ["joy", "anger"]}
        answers = iter([
            {"answer": "Noise"}, {"answer": "Yes"}, {"answer": "Yes"},
            {"answers": ["Reference to previous post"]}, {"answers": ["Annotator Error"]},
        ])

        def fake_server(host, path, payload):
            return {"message": {"content": json.dumps(next(answers))}}

        with patch.object(experiment, "http_json", side_effect=fake_server):
            tree_trace = []
            experiment.predict_tree("host", "model", item, 0, 42, tree_trace)
            direct_trace = []
            experiment.predict_direct("host", "model", item, 0, 42, direct_trace)

        self.assertEqual(len(tree_trace), 4)
        for step in tree_trace:
            prompt = step["prompt"]
            self.assertTrue(prompt.startswith(experiment.TREE_CONTEXT))
            for category, leaves in experiment.GROUPS.items():
                self.assertIn(category, prompt)
                for leaf in leaves:
                    self.assertIn(leaf, prompt)
            self.assertIn("No (Noise only) -> Annotator Error", prompt)
            self.assertIn("Information requires Yes to both questions", prompt)
        self.assertNotIn("Previous decisions:", tree_trace[0]["prompt"])
        self.assertIn("Previous decisions:", tree_trace[-1]["prompt"])
        self.assertNotIn("Full decision tree", direct_trace[0]["prompt"])

    def test_paired_score_excludes_unpaired_failures(self):
        refs = [{"id": "1", "labels": {"Annotator Error"}},
                {"id": "2", "labels": {"Annotator Error"}}]
        tree = {"1": {"Annotator Error"}, "2": {"Annotator Error"}}
        direct = {"1": {"Annotator Error"}}
        result = experiment.paired_score(tree, direct, refs, ["Annotator Error"],
                                         ["Annotator Error"], 42)
        self.assertEqual(result["paired_texts"], 1)
        self.assertEqual(result["difference"], 0)
        self.assertEqual(result["ci_2_5"], "")

    def test_cli_writes_results_and_keeps_failures_visible(self):
        def fake_server(host, path, payload=None, timeout=600):
            if path == "/api/tags":
                return {"models": [{"name": "model", "digest": "digest"}]}
            if path == "/api/version":
                return {"version": "test"}
            prompt = payload["messages"][0]["content"]
            if "\n\nIs this Information" in prompt:
                answer = {"answer": "Noise"}
            elif "\n\nIs either candidate emotion plausible?" in prompt:
                answer = {"answer": "No"}
            else:
                answer = {"answers": ["not a valid label"]}
            return {"message": {"content": json.dumps(answer)}}

        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "result"
            with patch.object(experiment, "http_json", side_effect=fake_server):
                result = experiment.main([
                    "--input", str(experiment.DEFAULT_INPUTS[1]), "--output", str(output),
                    "--models", "model", "--sample", "1",
                ])
            self.assertEqual(result, 1)
            records = [json.loads(line) for line in (output / "runs.jsonl").read_text().splitlines()]
            self.assertEqual([row["status"] for row in records], ["ok", "error"])
            with (output / "summary.csv").open(newline="") as file:
                summaries = list(csv.DictReader(file))
            self.assertEqual([row["coverage"] for row in summaries], ["1.0", "0.0"])
            self.assertTrue((output / "paired_comparison.csv").is_file())
            with (output / "labels" / "goemotions_final_subset_with_columns_tree.csv").open(
                newline=""
            ) as file:
                tree_rows = list(csv.DictReader(file))
            with (output / "labels" / "goemotions_final_subset_with_columns_direct.csv").open(
                newline=""
            ) as file:
                direct_rows = list(csv.DictReader(file))
            self.assertEqual(len(tree_rows), 1)
            self.assertEqual(direct_rows, [])
            self.assertEqual(tree_rows[0]["Annotator Error"], "1")
            self.assertEqual(tree_rows[0]["difficulty"], "")
            self.assertEqual(tree_rows[0]["comment"], "")

    def test_label_csv_matches_human_schema_and_preserves_input_ids(self):
        def fake_server(host, path, payload=None, timeout=600):
            if path == "/api/tags":
                return {"models": [{"name": "model-a"}, {"name": "model-b"}]}
            if path == "/api/version":
                return {"version": "test"}
            prompt = payload["messages"][0]["content"]
            if "\n\nIs this Information" in prompt:
                answer = {"answer": "Information"}
            elif "\n\nWithin Annotator Identity" in prompt:
                answer = {"answers": ["Different life experience"]}
            else:
                answer = {"answers": ["Labels are similar"]}
            return {"message": {"content": json.dumps(answer)}}

        expected_columns = [
            "annotator", "Index", "text_id", "hidden_emo_text", "candidate_emotions",
            "information", "noise", "either_emotion_plausible", "text_misses_information",
            "Annotator Error", "Annotator Identity", "Missing external reference",
            "Label uncertainty", "Temporal Ambiguity", "Different life experience",
            "Difference in personality", "Difference in moral values", "Reference to unknown entity",
            "Reference to previous post", "Labels are similar", "Correct label is missing",
            "One after another", "At the same time", "Topic vs. event", "difficulty", "comment",
        ]
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "result"
            args = ["--output", str(output), "--models", "model-a", "model-b", "--sample", "1"]
            with patch.object(experiment, "http_json", side_effect=fake_server):
                self.assertEqual(experiment.main(args), 0)
            for path in experiment.DEFAULT_INPUTS:
                with path.open(newline="", encoding="utf-8-sig") as file:
                    source = {row["text_id"]: row for row in csv.DictReader(file)}
                for condition in ("tree", "direct"):
                    export = output / "labels" / f"{path.stem}_{condition}.csv"
                    with export.open(newline="") as file:
                        reader = csv.DictReader(file)
                        rows = list(reader)
                        self.assertEqual(reader.fieldnames, expected_columns)
                    self.assertEqual([row["annotator"] for row in rows], ["model-a", "model-b"])
                    for row in rows:
                        original = source[row["text_id"]]
                        self.assertEqual(row["Index"], original.get("Index") or row["text_id"])
                        self.assertEqual(row["hidden_emo_text"],
                                         original.get("hidden_emo_text") or original["text"])
                        self.assertEqual(row["candidate_emotions"],
                                         original.get("candidate_emotions") or original["emotion_labels"])
                        self.assertEqual(row["difficulty"], "")
                        self.assertEqual(row["comment"], "")
                        self.assertEqual(row["Different life experience"],
                                         "1" if condition == "tree" else "0")
                        self.assertEqual(row["Labels are similar"],
                                         "1" if condition == "direct" else "0")
                        self.assertEqual(row["information"], "1" if condition == "tree" else "0")
                        self.assertEqual(row["noise"], "0" if condition == "tree" else "1")
                    items, annotations, legacy = experiment.load_reference(export)
                    self.assertFalse(legacy)
                    self.assertEqual(len(items), 1)
                    self.assertEqual(len(annotations), 2)


if __name__ == "__main__":
    unittest.main()
