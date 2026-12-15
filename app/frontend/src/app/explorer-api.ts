import { HttpClient, HttpErrorResponse, HttpParams } from '@angular/common/http';
import { Injectable, inject } from '@angular/core';
import { Observable, catchError, switchMap, throwError } from 'rxjs';

import {
  CaseDetail,
  CaseSummary,
  FactClauses,
  FactList,
  RetrievalRun,
  SearchKind,
  SourceText,
} from './api-models';
import { RuntimeConfig } from './runtime-config';

/** Code points of source text shown on each side of a quote. */
export const FRAGMENT_CONTEXT = 300;

/** What a failed call to the API (or to its configuration) says, ready for the page. */
export class ApiError extends Error {
  constructor(
    readonly status: number,
    message: string,
  ) {
    super(message);
    this.name = 'ApiError';
  }
}

/** The clause ranking asked for: one variant and one search of the stored run, top k. */
export interface ClauseQuery {
  variant: string;
  search: SearchKind;
  efSearch: number | null;
  k: number;
}

/** The explorer API's read-only endpoints (app/backend/hugin/api/app.py), GET only. */
@Injectable({ providedIn: 'root' })
export class ExplorerApi {
  private readonly http = inject(HttpClient);
  private readonly config = inject(RuntimeConfig);

  cases(): Observable<CaseSummary[]> {
    return this.get('/cases');
  }

  caseDetail(caseId: string): Observable<CaseDetail> {
    return this.get(`/cases/${enc(caseId)}`);
  }

  facts(caseId: string): Observable<FactList> {
    return this.get(`/cases/${enc(caseId)}/facts`);
  }

  retrieval(caseId: string): Observable<RetrievalRun> {
    return this.get(`/cases/${enc(caseId)}/retrieval`);
  }

  /** The fragment of a source around a span, the span marked (offsets in code points). */
  sourceText(caseId: string, sourceId: string, start: number, end: number): Observable<SourceText> {
    const params = new HttpParams()
      .set('start', start)
      .set('end', end)
      .set('context', FRAGMENT_CONTEXT);
    return this.get(`/cases/${enc(caseId)}/sources/${enc(sourceId)}/text`, params);
  }

  factClauses(caseId: string, factId: string, query: ClauseQuery): Observable<FactClauses> {
    let params = new HttpParams()
      .set('variant', query.variant)
      .set('search', query.search)
      .set('k', query.k);
    if (query.efSearch !== null) {
      params = params.set('ef_search', query.efSearch);
    }
    return this.get(`/cases/${enc(caseId)}/facts/${enc(factId)}/clauses`, params);
  }

  private get<T>(path: string, params?: HttpParams): Observable<T> {
    return this.config.apiBase().pipe(
      catchError((error: unknown) => throwError(() => toApiError(error, 'config.json'))),
      switchMap((base) =>
        this.http
          .get<T>(`${base}${path}`, { params })
          .pipe(catchError((error: unknown) => throwError(() => toApiError(error, 'API')))),
      ),
    );
  }
}

function enc(id: string): string {
  return encodeURIComponent(id);
}

/** An error the page can show: the HTTP status and the API's own `detail`, if it gave one. */
export function toApiError(error: unknown, what: string): ApiError {
  if (error instanceof ApiError) {
    return error;
  }
  if (error instanceof HttpErrorResponse) {
    if (error.status === 0) {
      return new ApiError(0, `${what}: brak połączenia (czy API działa?)`);
    }
    return new ApiError(error.status, `${what}: HTTP ${error.status}${detailOf(error.error)}`);
  }
  const message = error instanceof Error ? error.message : String(error);
  return new ApiError(0, `${what}: ${message}`);
}

function detailOf(body: unknown): string {
  if (typeof body === 'object' && body !== null && 'detail' in body) {
    const detail = body.detail;
    if (typeof detail === 'string') {
      return ` — ${detail}`;
    }
    if (Array.isArray(detail)) {
      return ' — nieprawidłowe zapytanie';
    }
  }
  return '';
}
