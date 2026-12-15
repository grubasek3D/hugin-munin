# Licence for the synthetic data and the documentation

Copyright 2026 Maksymilian Dwornikowski

The synthetic data and the documentation of this repository are licensed under the Creative Commons Attribution 4.0 International licence (CC BY 4.0, SPDX identifier `CC-BY-4.0`). The canonical text of the licence is at <https://creativecommons.org/licenses/by/4.0/legalcode>, and its summary is at <https://creativecommons.org/licenses/by/4.0/>.

Everything else in the repository, including the code, the tests, the scripts, the configuration and the prompts, is licensed under the Apache License, Version 2.0 ([LICENSE](LICENSE)), except the third-party files listed below.

## Paths this licence covers

- `testdata/`: the synthetic cases (source documents, manifests, answer keys and their build files), the procedures of the fictional hospital and the proposals for new clauses, the retrieval query sets, and the canary fixtures.
- `app/backend/tests/fixtures/cases/` and `app/backend/tests/fixtures/renderings/`: the synthetic fixture cases and their expected renderings.
- `docs/` and every `README.md` file in the repository.

## Where the data comes from, and what was checked

The cases and the procedures were written for this repository, as fiction, by the author with hosted AI models. The project's data rule forbids real patient data, real hospital cases and filled-in real documents in the repository. Identity values in the cases are `${name}` placeholders, not names. Each procedure states that it was written for this repository and that no hospital's text was used.

What has not been checked: no comparison has been made between the procedures and real hospitals' documents, so a close paraphrase of one, through the models that wrote the text, is not ruled out. No clinician has reviewed the cases.

## Text written with AI models

Hosted AI models wrote most of the synthetic data and the documentation, under the author's direction. Whether copyright attaches to such text depends on the jurisdiction. The CC BY grant covers only the rights the author holds in it.

## Attribution

A suggested form: "Hugin Munin demonstrator, synthetic data and documentation, by Maksymilian Dwornikowski, CC BY 4.0", with a link to this repository.

## What neither licence covers

Neither licence covers third-party material. The repository holds a few third-party files, each under its own terms:

- the scaffolding that the Angular CLI generated when the frontend was created, some of it since edited: in `app/frontend/`, `angular.json`, the `tsconfig*.json` files, `src/main.ts`, `.editorconfig`, the `.vscode/` files and `public/favicon.ico`. `.editorconfig`, `.vscode/extensions.json` and the favicon are byte-identical to the CLI's templates. The CLI's package states the MIT licence;
- `supabase/config.toml`, which starts from the Supabase CLI's template (the CLI's package states the MIT licence) and carries this project's settings and comments.

The repository names or installs other third-party material, but holds none of it:

- the dependencies listed in `app/backend/poetry.lock`, `app/frontend/package-lock.json` and `tools/supabase/package-lock.json`;
- the container images (Neo4j, Supabase);
- the model weights and the embedder file;
- the model router's engine;
- the Chromium headless shell that `scripts/fetch-playwright.sh` downloads for the browser tests.

The names of published review methods that the documents mention are not covered either. Those methods are, for example, the London Protocol and the Structured Judgement Review.
