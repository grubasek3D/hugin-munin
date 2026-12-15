import { HttpClient } from '@angular/common/http';
import { Injectable, inject } from '@angular/core';
import { Observable, map, shareReplay } from 'rxjs';

/** The runtime configuration file, served next to the app (public/config.json). */
export const CONFIG_URL = 'config.json';

/**
 * Where the API is, read at run time from `config.json` (rules/frontend.md: never a host
 * compiled into the bundle). The API serves the page, so the base is a path on the page's own
 * origin; anything else is refused (the page's content security policy would block it anyway).
 */
@Injectable({ providedIn: 'root' })
export class RuntimeConfig {
  private readonly http = inject(HttpClient);
  // One request for the page's life; a failed one is not kept, so the next call tries again.
  private readonly base$ = this.http
    .get<unknown>(CONFIG_URL)
    .pipe(map(readApiBase), shareReplay({ bufferSize: 1, refCount: false }));

  /** The API's base path, without a trailing slash. */
  apiBase(): Observable<string> {
    return this.base$;
  }
}

/** The `apiBase` of a parsed `config.json`: a path on this origin, such as `/api`. */
export function readApiBase(config: unknown): string {
  const base =
    typeof config === 'object' && config !== null && 'apiBase' in config
      ? config.apiBase
      : undefined;
  if (typeof base !== 'string' || !/^\/(?![/\\])[^\s\\?#]*$/.test(base)) {
    throw new Error('apiBase must be a path on this origin, such as /api');
  }
  return base.replace(/\/+$/, '');
}
