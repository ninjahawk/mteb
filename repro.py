import tempfile, mteb
from pathlib import Path
from mteb import HybridSearch
from mteb.cache import ResultCache
from mteb.mocks.mock_tasks import MockRetrievalTask
def score(cache, **kw):
    models = [mteb.get_model("mteb/baseline-random-encoder", **kw), mteb.get_model("mteb/baseline-random-encoder")]
    return mteb.evaluate(HybridSearch(models), MockRetrievalTask(), cache=cache)[0].get_score()
c = ResultCache(Path(tempfile.mkdtemp()))
print("RESULT default", score(c)); print("RESULT embed_dim=10 shared cache", score(c, embed_dim=10)); print("RESULT embed_dim=10 no cache", score(None, embed_dim=10))
