"""Offline evaluation of the matching model (UC-50, phase 11).

Once a day the worker reads what candidates did with their recommendation lists and writes Precision@K, Recall@K and
NDCG@K per matching model version into ``evaluation_results``. recruitment-be reads that table for UC-51.
"""
