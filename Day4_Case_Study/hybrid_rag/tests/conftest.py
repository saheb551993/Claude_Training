import os
os.environ["KG_EXTRACT"] = "rules"   # tests must not call the LLM for graph extraction
