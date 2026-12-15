import { ChangeDetectionStrategy, Component, input, output } from '@angular/core';

import { Fact } from '../api-models';

/**
 * The key's facts as buttons; a click picks one. Its styles live in fact-list.scss, imported by
 * the global stylesheet (no component styles: the page's content security policy allows no
 * inline style element, which Angular would add for them).
 */
@Component({
  selector: 'app-fact-list',
  standalone: true,
  changeDetection: ChangeDetectionStrategy.OnPush,
  templateUrl: './fact-list.html',
})
export class FactList {
  readonly facts = input.required<Fact[]>();
  readonly selectedId = input<string | null>(null);
  readonly factSelected = output<Fact>();
}
