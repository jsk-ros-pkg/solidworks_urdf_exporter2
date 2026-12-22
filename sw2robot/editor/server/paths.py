"""Where the editor and its data are on disk."""
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # sw2robot/editor


PACKAGE_ROOT = os.path.dirname(HERE)


PROJECT_ROOT = os.path.dirname(PACKAGE_ROOT)


WEB_DIR = os.path.join(HERE, "web")


def _app_data_dir():
    """Writable base for runtime side-files (the default package root, the
    client report).  A PyInstaller-frozen exe's PROJECT_ROOT
    lives INSIDE the read-only bundle, so fall back to a stable Windows temp
    dir there; a source checkout keeps using the repo root, so the dev workflow
    is unchanged."""
    if getattr(sys, "frozen", False):
        d = os.path.join(tempfile.gettempdir(), "sw2robot")
        os.makedirs(d, exist_ok=True)
        return d
    return PROJECT_ROOT


# repo root in a checkout; %TEMP%\sw2robot in a frozen .exe
_DATA_DIR = _app_data_dir()
