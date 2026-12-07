"""Bundle the authoritative registries without maintaining duplicate YAML files."""
from pathlib import Path
from shutil import copy2

from setuptools import setup
from setuptools.command.build_py import build_py


class BuildWithRegistries(build_py):
    def run(self):
        super().run()
        destination = Path(self.build_lib) / "textrag_lab" / "_registry"
        destination.mkdir(parents=True, exist_ok=True)
        for source in (Path(__file__).parent / "registry").glob("*.yaml"):
            copy2(source, destination / source.name)


setup(cmdclass={"build_py": BuildWithRegistries})
