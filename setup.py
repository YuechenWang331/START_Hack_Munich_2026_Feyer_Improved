from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext


class OptionalBuildExt(build_ext):
    """Build the C LU kernel when a compiler is available; otherwise keep the NumPy fallback."""

    def run(self):
        try:
            super().run()
        except Exception as error:  # no compiler, missing headers, ...
            print(f"differometor: C kernel not built ({error}); using the NumPy implementation")

    def build_extension(self, ext):
        try:
            super().build_extension(ext)
        except Exception as error:
            print(f"differometor: C kernel not built ({error}); using the NumPy implementation")


setup(
    ext_modules=[
        Extension(
            "differometor._lu_kernel",
            sources=["differometor/_lu_kernel.c"],
            extra_compile_args=["-O3", "-std=c99"],
        )
    ],
    cmdclass={"build_ext": OptionalBuildExt},
)
