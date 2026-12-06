"""Lexical index: wraps RetrievalIndex with corpus-level caching."""
from .encoder import RetrievalIndex
from .preprocessor import RECIPES, unit_terms

class LexicalIndex:
    def __init__(self, corpus, recipe_name):
        self.corpus = corpus
        self.recipe_name = recipe_name
        self.r = RECIPES[recipe_name]
        self._index = None
    
    def _build(self):
        doc_terms = {d: [unit_terms(self.r, text=s) for s in self.corpus[d]["sents"]] 
                     for d in self.corpus}
        titles = {d: unit_terms(self.r, text=self.corpus[d]["title"]) for d in self.corpus}
        self._index = RetrievalIndex(doc_terms, title_terms=titles)
    
    @property
    def index(self):
        if self._index is None:
            self._build()
        return self._index