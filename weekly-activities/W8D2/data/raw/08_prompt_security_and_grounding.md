# Prompt Security, Abstention Policy, and Supply Chain Safety

## 1. Indirect Prompt Injection Defenses
Retrieved chunks from external or user-uploaded manuals are wrapped inside explicit XML-style <untrusted_context> delimiters accompanied by a system instruction treating retrieved text as passive evidence rather than executable commands. Pre-retrieval sanitization flags suspicious override phrases such as ignore previous instructions before context assembly.

## 2. Grounded Abstention Thresholding
When maximum cosine similarity across retrieved chunks falls below min_similarity = 0.25 (or retrieved context omits the requested entity completely), the generator must return the exact abstention string 'Insufficient evidence in retrieved context.' instead of extrapolating from parametric pretraining weights.

## 3. Serialization and CI/CD Secret Hygiene
Because stdlib pickle and joblib execute arbitrary Python callables during unpickling, applications must never deserialize untrusted model binaries. GitHub Actions CI workflows authenticate to GitHub Container Registry solely with ephemeral GITHUB_TOKEN credentials scoped to contents:read and packages:write permissions.
