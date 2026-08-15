# Requirements

The task was to build an intelligent question-answering system over a plant's corporate knowledge base. That knowledge base is an internal DokuWiki holding documentation for the organisation's services, regulations and procedures. When work started, staff searched it by hand — walking the wiki's section tree or using the built-in full-text search — which, at that volume of documentation, cost significant time and still did not guarantee a relevant answer.

The goal was a system that takes a question in natural language and composes an answer from the wiki's own content, with links to the sources it used. Retrieval-Augmented Generation (RAG) was chosen for this: vector search over pre-indexed document fragments, combined with answer generation by a large language model.

Constraints the system had to satisfy:

- Deploy on the plant's own server, with no data leaving for external services.
- Handle both Russian and English content.
- Respond fast enough for interactive use.
- Expose a web interface that needs no special technical training from staff.
