# test_sample.py
def test_env(pytestconfig):
    env = pytestconfig.getoption("--env")
    assert env in ("dev", "test", "prod")
