"""Settings for building Ducking.app. scripts/make-app.sh runs this file."""

from setuptools import setup

setup(
    name="Ducking",
    app=["ducking_app.py"],
    options={
        "py2app": {
            "iconfile": "Ducking.icns",
            "packages": [
                "ducking_core",
                "numpy",
                "onnxruntime",
                "scipy",
                "soundfile",
                "_soundfile_data",
            ],
            "includes": ["tkinter", "_cffi_backend"],
            "plist": {
                "CFBundleName": "Ducking",
                "CFBundleIdentifier": "com.mikeyjarrell.ducking",
                "CFBundleShortVersionString": "2.0.0",
                "CFBundleVersion": "2.0.0",
                "NSHighResolutionCapable": True,
            },
        }
    },
)
