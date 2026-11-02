"""Load Plancraft 0.4.9 on Windows despite its slash-based tag-name parser."""
import glob
import os
from unittest.mock import patch


def load():
    original = glob.glob

    def portable_glob(*args, **kwargs):
        return [path.replace("\\", "/") for path in original(*args, **kwargs)]

    # The override exists only during the synchronous upstream import. No installed
    # package files are changed, and normal application glob behavior is restored.
    with patch.object(glob, "glob", portable_glob if os.name == "nt" else original):
        from plancraft.simple import PlancraftGymWrapper, get_plancraft_examples
        from plancraft.environment.planner import get_subplans
    return PlancraftGymWrapper, get_plancraft_examples, get_subplans
