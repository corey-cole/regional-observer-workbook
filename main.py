import json
from pathlib import Path

#
# This file is unrelated to the library.  It provides macro definitions to MkDocs
#


def define_env(env):
    """
    This is the hook for defining variables, macros and filters
    """

    @env.macro
    def load_form_data(revision: str, form_id: str, page: str = "page1"):
        """
        Loads the v2 `<page>.schema.json` asset for a specific form_id and returns it as a dict.
        """
        project_root = Path(env.project_dir)
        json_path = (
            project_root
            / "src"
            / "regional_observer_workbook"
            / "assets"
            / revision
            / form_id
            / f"{page}.schema.json"
        )

        if not json_path.exists():
            return {"error": f"File not found: {json_path}"}

        with open(json_path, "r", encoding="utf-8") as f:
            return json.load(f)
