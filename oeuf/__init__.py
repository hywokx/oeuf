"""OEUF (Optimistic Estimates for Unfairness Flagging): exact search for unfair subgroups of a classifier."""
from .search import GAMMA, ENGINES, BitsetData, ProjData, oeuf, search_all, search_most

__version__ = "1.0.0"
__all__ = ["GAMMA", "ENGINES", "BitsetData", "ProjData", "oeuf", "search_all", "search_most"]
