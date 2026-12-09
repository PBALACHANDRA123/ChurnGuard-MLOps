from core import run
def test_demo():
    result=run({"months":2,"complaints":1})
    assert 0<=result['probability']<=1
