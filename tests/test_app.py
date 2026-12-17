"""Testes de execução do Streamlit (AppTest, não browser visual)."""

import unittest
from pathlib import Path

from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]


class TestApp(unittest.TestCase):
    def test_load_and_filters(self):
        app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30).run()
        self.assertFalse(app.exception)
        self.assertEqual(len(app.tabs), 3)
        app.selectbox[0].select("Financeiro").run()
        self.assertFalse(app.exception)
        app.checkbox[0].check().run()
        self.assertFalse(app.exception)
        app.checkbox[1].check().run()
        self.assertFalse(app.exception)


if __name__ == "__main__":
    unittest.main()
