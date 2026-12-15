import { readApiBase } from './runtime-config';

describe('readApiBase', () => {
  it('takes a path on this origin, without a trailing slash', () => {
    expect(readApiBase({ apiBase: '/api' })).toBe('/api');
    expect(readApiBase({ apiBase: '/explorer/api/' })).toBe('/explorer/api');
  });

  it.each([
    { apiBase: 'http://127.0.0.1:54680/api' },
    { apiBase: '//elsewhere.example/api' },
    { apiBase: '/\\elsewhere.example' },
    { apiBase: 'api' },
    { apiBase: '/api?x=1' },
    { apiBase: 42 },
    {},
    null,
    'api',
  ])('refuses %j', (config) => {
    expect(() => readApiBase(config)).toThrow(/apiBase must be a path on this origin/);
  });
});
