# -*- mode: python ; coding: utf-8 -*-
"""
PyInstaller spec for MLB Prop Predictor
Build from the app/ directory:
    pyinstaller MLBPropPredictor.spec
"""
from pathlib import Path
import sys

APP_DIR = Path(SPECPATH)

a = Analysis(
    [str(APP_DIR / "launch_gui.py")],
    pathex=[str(APP_DIR)],
    binaries=[],
    datas=[
        # Bundle the entire frontend
        (str(APP_DIR / "gui" / "frontend"), "gui/frontend"),
        # Bundle config defaults
        (str(APP_DIR / "config"), "config"),
    ],
    hiddenimports=[
        # FastAPI / uvicorn
        "uvicorn",
        "uvicorn.logging",
        "uvicorn.loops",
        "uvicorn.loops.auto",
        "uvicorn.protocols",
        "uvicorn.protocols.http",
        "uvicorn.protocols.http.auto",
        "uvicorn.protocols.websockets",
        "uvicorn.protocols.websockets.auto",
        "uvicorn.lifespan",
        "uvicorn.lifespan.on",
        "fastapi",
        "fastapi.staticfiles",
        "fastapi.responses",
        "fastapi.middleware.cors",
        "starlette.staticfiles",
        "starlette.responses",
        "aiofiles",
        # pywebview / macOS
        "webview",
        "webview.platforms.cocoa",
        "objc",
        # yaml
        "yaml",
        # other stdlib
        "email.mime.multipart",
        "email.mime.text",
    ],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[],
    noarchive=False,
)

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="MLBPropPredictor",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    console=False,        # no terminal window
    disable_windowed_traceback=False,
    argv_emulation=True,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=True,
    upx_exclude=[],
    name="MLBPropPredictor",
)

app = BUNDLE(
    coll,
    name="MLBPropPredictor.app",
    icon=None,             # swap in a .icns later
    bundle_identifier="com.mlbproppredictor.app",
    info_plist={
        "NSHighResolutionCapable": True,
        "NSRequiresAquaSystemAppearance": False,   # supports dark mode
        "LSMinimumSystemVersion": "11.0",
        "CFBundleShortVersionString": "1.0.0",
    },
)
