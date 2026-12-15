# Clinical assistant library

The assistant (`backend/app/services/rag.py`) answers with sentences quoted
verbatim from two kinds of source, each cited with every quote:

- **Published guidelines**, built by `scripts/build_rag_library.py` into
  `local-data/rag/library.json` from Europe PMC (open access, CC BY-NC-SA 4.0):
  - Raman R et al. Diabetic retinopathy screening guidelines in India: AIOS DR
    task force and VRSI Consensus Statement. Indian J Ophthalmol 2021;69(3):678-688.
  - Operational guidelines for diabetic retinopathy in India: Summary.
    Indian J Ophthalmol 2020.
  - Vashist P et al. Prevalence of diabetic retinopathy in India: Results from
    the National Survey 2015-19. Indian J Ophthalmol 2021;69(11):3087-3094.

  The texts are fetched, not committed: their share-alike licence would
  otherwise extend to this repository.
- **Model documentation**, generated at start-up from the active model card and
  the validation records in `experiments/validation/`, plus the project's
  stated limitations. Every number is read from a file a script wrote.

No language model writes the answer, so the assistant cannot invent one: a
question the library does not cover gets "no passage answers this". Retrieval
is BM25 over ~120 passages; at this scale a vector database is setup cost with
no benefit. It restates a screening's stored result and never grades.
