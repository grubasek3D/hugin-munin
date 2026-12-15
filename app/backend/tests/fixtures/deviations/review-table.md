# Clause typing: review table

Typing file sha256 `@TYPING_SHA256@`, format 1. Clauses: 10; typed 9; untyped 1 (no entry 1, stale hash 0). A horizon not shown is the default, 360 min. Markdown and HTML in the cells are escaped.

| Clause | Text | Kind | Events | Stems | Limit | limit_from | not_checked | Reviewer's note |
|---|---|---|---|---|---|---|---|---|
| ST-PR-77.1.1 | 1.1. Po wyniku próby 7 lub więcej pielęgniarka natychmiast powiadamia lekarza. | presence | trigger: ev.score_7_plus (wynik próby 7 lub więcej); expect: ev.call_doctor (powiadomienie lekarza) | trigger: value &gt;= 7; expect: \[lekarz\] + \[powiadom \| wezwa\] | 15 min | interpretation: natychmiast | kto powiadomił |  |
| ST-PR-77.1.2 | 1.2. Lekarz ocenia pacjenta w ciągu 30 minut od powiadomienia. | interval | from: ev.call_doctor (powiadomienie lekarza); to: ev.doctor_assessment (ocena lekarska) | from: \[lekarz\] + \[powiadom \| wezwa\]; to: no stems | 30 min | clause |  |  |
| ST-PR-77.1.3 | 1.3. Przy wyniku 5 lub 6 pomiar powtarza się co godzinę, przy 7 co 30 minut, przy 4 co 4 godziny. | frequency | parameter: par.news2 — NEWS2 (suma punktów) |  | 5 to 6: 60 min | clause |  |  |
| ST-PR-77.1.4 | 1.4. Posiew pobiera się przed podaniem antybiotyku. | order | first: ev.culture (pobranie posiewu); then: ev.antibiotic (podanie antybiotyku) | first: \[posiew\]; then: \[antybiot\] |  |  |  |  |
| ST-PR-77.1.5 | 1.5. Na dyżurze nocnym są co najmniej 3 pielęgniarki. | threshold | subject: ev.night_nurses (liczba pielęgniarek na dyżurze nocnym) | subject: \[pielęgniar\] | at least 3 | clause |  |  |
| ST-PR-77.1.6 | 1.6. Kartę obserwacji wypełnia się w każdej rundzie. | grid: missed_round |  |  |  |  |  |  |
| ST-PR-77.1.7 | 1.7. Zlecenie ustne lekarz zapisuje niezwłocznie \| w karcie zleceń. | grid: verbal_order |  |  | 60 min | interpretation: niezwłocznie |  |  |
| ST-PR-77.2.1 | 2.1. Procedura dotyczy oddziału próbnego ZZTEKSTKLAUZULIZZ. | not_checkable |  |  |  |  |  |  |
| ST-PR-77.2.2 | 2.2. Lekarz opisuje rozmowę z rodziną. | untyped: no_entry |  |  |  |  |  |  |
| ST-PR-77.2.3 | 2.3. Antybiotyk podaje się w ciągu 60 minut przed nacięciem skóry. | interval, before | from: ev.antibiotic (podanie antybiotyku); to: ev.incision (nacięcie skóry) | from: \[antybiot\]; to: value \[nacię\] | 60 min; horizon 120 min | clause |  |  |

## Events

| Event | Label | Selector |
|---|---|---|
| ev.antibiotic | podanie antybiotyku | facts: kinds administration; statuses done; stems \[antybiot\] |
| ev.call_doctor | powiadomienie lekarza | facts: kinds escalation_call, consultation; statuses done, unknown; stems \[lekarz\] + \[powiadom \| wezwa\] |
| ev.culture | pobranie posiewu | facts: kinds procedure, order; statuses done; stems \[posiew\] |
| ev.doctor_assessment | ocena lekarska | facts: kinds consultation; statuses done |
| ev.incision | nacięcie skóry | observations: par.zdarzenie — zdarzenie (indukcja, cięcie, koniec operacji, ekstubacja); value stems \[nacię\] |
| ev.night_nurses | liczba pielęgniarek na dyżurze nocnym | facts: kinds other; statuses done, unknown; stems \[pielęgniar\] |
| ev.score_7_plus | wynik próby 7 lub więcej | observations: par.news2 — NEWS2 (suma punktów); value &gt;= 7 |
