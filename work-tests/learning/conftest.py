# conftest.py
import pytest


def pytest_addoption(parser):
    parser.addoption(
        "--env",
        action="store",
        default="test",
        choices=("dev", "test", "prod"),
        help="选择测试环境: dev, test, prod",
    )
