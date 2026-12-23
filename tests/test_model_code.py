from src.tracking.model_code import INFERENCE_FILES, copy_inference_code
from src.utils.config import PROJECT_ROOT


def test_inference_package_contains_only_serving_modules(tmp_path):
    package = tmp_path / "src"
    copy_inference_code(PROJECT_ROOT / "src", package)
    files = {path.relative_to(package).as_posix() for path in package.rglob("*") if path.is_file()}
    assert files == set(INFERENCE_FILES)
