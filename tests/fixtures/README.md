# Fixtures

`pages/` is a synthetic DokuWiki corpus used by the parser and chunker tests. Everything in it is invented — a fictional metallurgical plant and its MES system. No page from the customer's wiki is here, and none should ever be added.

**The corpus is deliberately in Russian.** The system was built for a Russian-language wiki, and that is not incidental to the code: DokuWiki stores non-Latin page names URL-encoded on disk, so `_path_to_page_id` has to unquote every path segment separately. Translating the corpus to ASCII would delete the only coverage that keeps that code honest.

The corpus reproduces the markup quirks the parser actually tripped over:

| File | What it covers |
|---|---|
| `завод/сервисы/mes/01/010001.txt` | two root H2 sections with subsections, a Q&A block |
| `завод/сервисы/mes/020002.txt` | horizontal rules, images, internal links |
| `завод/сервисы/mes/080001.txt` | `{{...}}` attachments: images and PDFs |
| `завод/сервисы/mes/0406_%D0%B2%D0%B5%D1%81%D1%8B_....txt` | URL-encoded file name, nested lists |
| `завод/сервисы/mes/03%D1%81%D0%BF%D1%80/0301_....txt` | URL-encoded directory segment |
| `завод/сервисы/mes/n-mes-plandeploy.txt` | DokuWiki tables, Latin file name |
| `wiki/syntax.txt` | plain Latin namespace |

The `%D0%...` names are not a mistake: that is exactly how DokuWiki writes non-Latin page names to disk.
