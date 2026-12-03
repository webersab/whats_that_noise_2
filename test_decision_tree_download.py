import os
import tempfile
import unittest
from pathlib import Path

from streamlit.testing.v1 import AppTest


APP = Path(__file__).with_name("decision_tree.py")


class DownloadTests(unittest.TestCase):
    def setUp(self):
        self.previous_dir = Path.cwd()
        self.temporary = tempfile.TemporaryDirectory()
        os.chdir(self.temporary.name)
        Path("app_data").mkdir()
        Path("app_data/goemotions_final_subset_with_text_id.csv").write_text(
            'text,emotion_labels,text_id\nexample,"[\'joy\', \'fear\']",1\n',
            encoding="utf-8",
        )

    def tearDown(self):
        os.chdir(self.previous_dir)
        self.temporary.cleanup()

    def app(self, password=None):
        app = AppTest.from_file(str(APP))
        if password is not None:
            app.secrets["download_password"] = password
        app.run()
        self.assertFalse(app.exception)
        return app

    def test_download_disabled_without_secret(self):
        Path("decision_tree_labels.csv").write_text("Index\n1\n", encoding="utf-8")
        app = self.app()
        self.assertEqual(len(app.get("download_button")), 0)
        self.assertTrue(any("Downloads are disabled" in item.value for item in app.info))

    def test_only_correct_password_enables_download_even_when_all_texts_labeled(self):
        Path("decision_tree_labels.csv").write_text("Index\n1\n", encoding="utf-8")
        app = self.app("test-secret")
        self.assertTrue(any("All texts labeled" in item.value for item in app.success))
        self.assertEqual(len(app.get("download_button")), 0)
        app.text_input(key="download_password_input").set_value("wrong").run()
        self.assertEqual(len(app.get("download_button")), 0)
        self.assertTrue(any("Incorrect download password" in item.value for item in app.error))
        app.text_input(key="download_password_input").set_value("test-secret").run()
        self.assertFalse(app.exception)
        self.assertEqual(len(app.get("download_button")), 1)
        app.text_input(key="download_password_input").set_value("").run()
        self.assertEqual(len(app.get("download_button")), 0)

    def test_no_annotations_and_refresh_download(self):
        app = self.app("test-secret")
        app.text_input(key="download_password_input").set_value("test-secret").run()
        self.assertEqual(len(app.get("download_button")), 0)
        self.assertTrue(any("No annotations" in item.value for item in app.info))
        Path("decision_tree_labels.csv").write_text("Index\n1\n", encoding="utf-8")
        app.run()
        first_url = app.get("download_button")[0].proto.url
        Path("decision_tree_labels.csv").write_text("Index\n1\n2\n", encoding="utf-8")
        next(button for button in app.button if button.label == "Refresh download").click().run()
        self.assertNotEqual(first_url, app.get("download_button")[0].proto.url)
        self.assertFalse(app.exception)


if __name__ == "__main__":
    unittest.main()
